// Zero-copy CUDA kernels for GPU B1b (Affine GMC + trimmed tile residual)
// and GPU B2 (Geekerwan-style sparse grid PyrLK + RANSAC similarity voting).
//
// Operates directly on NVDEC uint8 Y planes without per-frame host sync or PCIe copies.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float sample_bilinear(
    const float* __restrict__ img, int w, int h, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), (float)(w - 1) - 1e-4f);
    y = fminf(fmaxf(y, 0.0f), (float)(h - 1) - 1e-4f);
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = min(x0 + 1, w - 1);
    int y1 = min(y0 + 1, h - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    float v00 = img[y0 * w + x0];
    float v10 = img[y0 * w + x1];
    float v01 = img[y1 * w + x0];
    float v11 = img[y1 * w + x1];
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy)
         + (v01 * (1.0f - fx) + v11 * fx) * fy;
}

// 1) NVDEC uint8 Y plane -> L0 float32 via box/area-averaged downsampling.
//    Also accumulates raw |cur - prev| into raw_diff_sum (atomicAdd) when prev_l0 != nullptr.
extern "C" __global__ void nv12_y_to_l0_f32(
    const uint8_t* __restrict__ y_ptr, int y_pitch, int src_w, int src_h,
    float* __restrict__ dst_l0, int dst_w, int dst_h,
    const float* __restrict__ prev_l0, float* __restrict__ raw_diff_sum) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float local_diff = 0.0f;
    if (x < dst_w && y < dst_h) {
        float sx0 = ((float)x * (float)src_w) / (float)dst_w;
        float sx1 = ((float)(x + 1) * (float)src_w) / (float)dst_w;
        float sy0 = ((float)y * (float)src_h) / (float)dst_h;
        float sy1 = ((float)(y + 1) * (float)src_h) / (float)dst_h;
        int ix0 = max(0, (int)floorf(sx0));
        int ix1 = min(src_w, max(ix0 + 1, (int)ceilf(sx1)));
        int iy0 = max(0, (int)floorf(sy0));
        int iy1 = min(src_h, max(iy0 + 1, (int)ceilf(sy1)));

        // Cap sampling stride to at most 4x4 taps for 4K->480p speed
        int step_x = max(1, (ix1 - ix0) / 4);
        int step_y = max(1, (iy1 - iy0) / 4);
        float sum = 0.0f;
        int cnt = 0;
        for (int yy = iy0; yy < iy1; yy += step_y) {
            const uint8_t* row = y_ptr + (size_t)yy * (size_t)y_pitch;
            for (int xx = ix0; xx < ix1; xx += step_x) {
                sum += (float)row[xx];
                cnt++;
            }
        }
        float val = sum / (float)max(1, cnt);
        int idx = y * dst_w + x;
        dst_l0[idx] = val;
        if (prev_l0 != nullptr) {
            local_diff = fabsf(val - prev_l0[idx]);
        }
    }

    if (prev_l0 != nullptr && raw_diff_sum != nullptr) {
        __shared__ float sdiff[256];
        int tid = threadIdx.y * blockDim.x + threadIdx.x;
        sdiff[tid] = local_diff;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) sdiff[tid] += sdiff[tid + s];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(raw_diff_sum, sdiff[0]);
    }
}

// 2) 2x box downsample for pyramid levels: L0 -> L1 -> L2
extern "C" __global__ void pyr_down_2x_f32(
    const float* __restrict__ src, int sw, int sh,
    float* __restrict__ dst, int dw, int dh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    int sx = min(x * 2, sw - 1);
    int sy = min(y * 2, sh - 1);
    int sx1 = min(sx + 1, sw - 1);
    int sy1 = min(sy + 1, sh - 1);
    float v = 0.25f * (src[sy * sw + sx] + src[sy * sw + sx1]
                     + src[sy1 * sw + sx] + src[sy1 * sw + sx1]);
    dst[y * dw + x] = v;
}

// 3) GPU 3-level Pyramidal Lucas-Kanade sparse optical flow + texture filter + FB check.
//    Grid: (n_pts, 1, 1), Block: (256, 1, 1) -> 15x15 = 225 active patch threads per point!
//    Outputs per point into pts_out[i * 5 + {0:px, 1:py, 2:qx, 3:qy, 4:ok}]
extern "C" __global__ void pyrlk_track_fb(
    const float* __restrict__ p0, const float* __restrict__ c0, int w0, int h0,
    const float* __restrict__ p1, const float* __restrict__ c1, int w1, int h1,
    const float* __restrict__ p2, const float* __restrict__ c2, int w2, int h2,
    int cols, int rows, float min_grad, float max_fb,
    float* __restrict__ pts_out) {
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_pts = cols * rows;
    if (pid >= n_pts) return;

    const int pr = pid / cols;
    const int pc = pid % cols;
    // Uniform interior grid [6%, 94%]
    const float base_x = (0.06f + 0.88f * ((float)pc / (float)max(1, cols - 1))) * (float)(w0 - 1);
    const float base_y = (0.06f + 0.88f * ((float)pr / (float)max(1, rows - 1))) * (float)(h0 - 1);

    const bool active = (tid < 225);
    const int ox = active ? ((tid % 15) - 7) : 0;
    const int oy = active ? ((tid / 15) - 7) : 0;

    __shared__ float s_buf[5][256];
    __shared__ float s_u, s_v, s_ok;
    __shared__ float s_gxx, s_gxy, s_gyy, s_det;

    if (tid == 0) {
        s_u = 0.0f;
        s_v = 0.0f;
        s_ok = 1.0f;
    }
    __syncthreads();

    // ---- Step A: Texture check at L0 (reject flat regions like smooth asphalt/sky) ----
    float gmag_local = 0.0f;
    if (active) {
        float x = base_x + (float)ox;
        float y = base_y + (float)oy;
        float gx = 0.5f * (sample_bilinear(p0, w0, h0, x + 1.0f, y)
                         - sample_bilinear(p0, w0, h0, x - 1.0f, y));
        float gy = 0.5f * (sample_bilinear(p0, w0, h0, x, y + 1.0f)
                         - sample_bilinear(p0, w0, h0, x, y - 1.0f));
        gmag_local = sqrtf(gx * gx + gy * gy);
    }
    s_buf[0][tid] = gmag_local;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[0][tid] += s_buf[0][tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        if ((s_buf[0][0] / 225.0f) < min_grad) {
            s_ok = 0.0f;
            pts_out[pid * 5 + 0] = base_x;
            pts_out[pid * 5 + 1] = base_y;
            pts_out[pid * 5 + 2] = base_x;
            pts_out[pid * 5 + 3] = base_y;
            pts_out[pid * 5 + 4] = 0.0f;
        }
    }
    __syncthreads();
    if (s_ok < 0.5f) return;

    // ---- Step B: Coarse-to-fine Inverse Compositional LK (L2 -> L1 -> L0) ----
    const float* p_imgs[3] = {p0, p1, p2};
    const float* c_imgs[3] = {c0, c1, c2};
    const int ws[3] = {w0, w1, w2};
    const int hs[3] = {h0, h1, h2};
    const float scales[3] = {1.0f, 0.5f, 0.25f};
    const int iters[3] = {5, 5, 6};

    for (int lvl = 2; lvl >= 0; --lvl) {
        const float* P = p_imgs[lvl];
        const float* C = c_imgs[lvl];
        const int W = ws[lvl];
        const int H = hs[lvl];
        const float lx = base_x * scales[lvl];
        const float ly = base_y * scales[lvl];

        if (tid == 0 && lvl < 2) {
            s_u *= 2.0f;
            s_v *= 2.0f;
        }
        __syncthreads();

        // Precompute template value & gradient (once per level!)
        float tval = 0.0f, ix = 0.0f, iy = 0.0f;
        if (active) {
            float x = lx + (float)ox;
            float y = ly + (float)oy;
            tval = sample_bilinear(P, W, H, x, y);
            ix = 0.5f * (sample_bilinear(P, W, H, x + 1.0f, y)
                       - sample_bilinear(P, W, H, x - 1.0f, y));
            iy = 0.5f * (sample_bilinear(P, W, H, x, y + 1.0f)
                       - sample_bilinear(P, W, H, x, y - 1.0f));
        }
        s_buf[0][tid] = ix * ix;
        s_buf[1][tid] = ix * iy;
        s_buf[2][tid] = iy * iy;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                s_buf[0][tid] += s_buf[0][tid + s];
                s_buf[1][tid] += s_buf[1][tid + s];
                s_buf[2][tid] += s_buf[2][tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_gxx = s_buf[0][0] + 1e-2f;
            s_gxy = s_buf[1][0];
            s_gyy = s_buf[2][0] + 1e-2f;
            s_det = s_gxx * s_gyy - s_gxy * s_gxy;
        }
        __syncthreads();
        if (s_det < 1e-2f) continue;

        for (int it = 0; it < iters[lvl]; ++it) {
            float bx = 0.0f, by = 0.0f;
            if (active) {
                float x = lx + (float)ox + s_u;
                float y = ly + (float)oy + s_v;
                float err = sample_bilinear(C, W, H, x, y) - tval;
                bx = ix * err;
                by = iy * err;
            }
            s_buf[3][tid] = bx;
            s_buf[4][tid] = by;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    s_buf[3][tid] += s_buf[3][tid + s];
                    s_buf[4][tid] += s_buf[4][tid + s];
                }
                __syncthreads();
            }
            if (tid == 0) {
                float sum_bx = -s_buf[3][0];
                float sum_by = -s_buf[4][0];
                float du = ( s_gyy * sum_bx - s_gxy * sum_by) / s_det;
                float dv = (-s_gxy * sum_bx + s_gxx * sum_by) / s_det;
                // Clamp single-step jump for stability
                du = fminf(fmaxf(du, -8.0f), 8.0f);
                dv = fminf(fmaxf(dv, -8.0f), 8.0f);
                s_u += du;
                s_v += dv;
            }
            __syncthreads();
        }
    }

    float qx = base_x + s_u;
    float qy = base_y + s_v;
    if (qx < 8.0f || qx > (float)(w0 - 9) || qy < 8.0f || qy > (float)(h0 - 9)) {
        if (tid == 0) {
            pts_out[pid * 5 + 0] = base_x;
            pts_out[pid * 5 + 1] = base_y;
            pts_out[pid * 5 + 2] = qx;
            pts_out[pid * 5 + 3] = qy;
            pts_out[pid * 5 + 4] = 0.0f;
        }
        return;
    }

    // ---- Step C: Backward verification at L0 starting from (-s_u, -s_v) ----
    __shared__ float s_ub, s_vb;
    if (tid == 0) {
        s_ub = -s_u;
        s_vb = -s_v;
    }
    __syncthreads();

    float cval = 0.0f, cix = 0.0f, ciy = 0.0f;
    if (active) {
        float x = qx + (float)ox;
        float y = qy + (float)oy;
        cval = sample_bilinear(c0, w0, h0, x, y);
        cix = 0.5f * (sample_bilinear(c0, w0, h0, x + 1.0f, y)
                    - sample_bilinear(c0, w0, h0, x - 1.0f, y));
        ciy = 0.5f * (sample_bilinear(c0, w0, h0, x, y + 1.0f)
                    - sample_bilinear(c0, w0, h0, x, y - 1.0f));
    }
    s_buf[0][tid] = cix * cix;
    s_buf[1][tid] = cix * ciy;
    s_buf[2][tid] = ciy * ciy;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_buf[0][tid] += s_buf[0][tid + s];
            s_buf[1][tid] += s_buf[1][tid + s];
            s_buf[2][tid] += s_buf[2][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_gxx = s_buf[0][0] + 1e-2f;
        s_gxy = s_buf[1][0];
        s_gyy = s_buf[2][0] + 1e-2f;
        s_det = s_gxx * s_gyy - s_gxy * s_gxy;
    }
    __syncthreads();

    if (s_det >= 1e-2f) {
        for (int it = 0; it < 5; ++it) {
            float bx = 0.0f, by = 0.0f;
            if (active) {
                float x = qx + (float)ox + s_ub;
                float y = qy + (float)oy + s_vb;
                float err = sample_bilinear(p0, w0, h0, x, y) - cval;
                bx = cix * err;
                by = ciy * err;
            }
            s_buf[3][tid] = bx;
            s_buf[4][tid] = by;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    s_buf[3][tid] += s_buf[3][tid + s];
                    s_buf[4][tid] += s_buf[4][tid + s];
                }
                __syncthreads();
            }
            if (tid == 0) {
                float sum_bx = -s_buf[3][0];
                float sum_by = -s_buf[4][0];
                float du = ( s_gyy * sum_bx - s_gxy * sum_by) / s_det;
                float dv = (-s_gxy * sum_bx + s_gxx * sum_by) / s_det;
                s_ub += fminf(fmaxf(du, -6.0f), 6.0f);
                s_vb += fminf(fmaxf(dv, -6.0f), 6.0f);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float fb = hypotf(s_u + s_ub, s_v + s_vb);
        float ok = (s_det >= 1e-2f && fb < max_fb) ? 1.0f : 0.0f;
        pts_out[pid * 5 + 0] = base_x;
        pts_out[pid * 5 + 1] = base_y;
        pts_out[pid * 5 + 2] = qx;
        pts_out[pid * 5 + 3] = qy;
        pts_out[pid * 5 + 4] = ok;
    }
}

// 4) Single-block 256-hypothesis GPU RANSAC 4-DOF Similarity Fit + Closed-Form Inlier LS Refit
//    + B2 residual voting score computation (ZERO CPU sync!).
//    Grid: (1, 1, 1), Block: (256, 1, 1)
//    model_out[0..7]: {a, b, tx, ty, cam_mag_full, b2_score, n_used, n_inliers}
extern "C" __global__ void ransac_similarity_and_b2(
    const float* __restrict__ pts_in, int n_pts,
    int w0, int h0, float scale_to_full, float inlier_thr,
    float* __restrict__ model_out) {
    const int tid = threadIdx.x;
    __shared__ float spx[640], spy[640], sqx[640], sqy[640];
    __shared__ int s_valid;
    __shared__ int s_inl[256];
    __shared__ float s_err_sum[256];
    __shared__ float s_ma[256], s_mb[256], s_mtx[256], s_mty[256];

    if (tid == 0) {
        int v = 0;
        for (int i = 0; i < n_pts && v < 640; ++i) {
            if (pts_in[i * 5 + 4] > 0.5f) {
                spx[v] = pts_in[i * 5 + 0];
                spy[v] = pts_in[i * 5 + 1];
                sqx[v] = pts_in[i * 5 + 2];
                sqy[v] = pts_in[i * 5 + 3];
                v++;
            }
        }
        s_valid = v;
    }
    __syncthreads();

    int nv = s_valid;
    if (nv < 12) {
        if (tid == 0) {
            model_out[0] = 1.0f; model_out[1] = 0.0f;
            model_out[2] = 0.0f; model_out[3] = 0.0f;
            model_out[4] = 0.0f; model_out[5] = 0.0f;
            model_out[6] = (float)nv; model_out[7] = 0.0f;
        }
        return;
    }

    // Deterministic hash-selected 2-point pair per thread (256 hypotheses in parallel)
    uint32_t h1 = ((uint32_t)(tid + 1) * 2654435761u) ^ 0x9e3779b9u;
    uint32_t h2 = ((uint32_t)(tid + 257) * 2246822519u) ^ 0x85ebca6bu;
    int i0 = (int)(h1 % (uint32_t)nv);
    int i1 = (int)(h2 % (uint32_t)nv);
    if (i1 == i0) i1 = (i0 + nv / 2) % nv;

    float dpx = spx[i1] - spx[i0];
    float dpy = spy[i1] - spy[i0];
    float denom = dpx * dpx + dpy * dpy;
    int cnt = 0;
    float esum = 1e9f;
    float a = 1.0f, b = 0.0f, tx = 0.0f, ty = 0.0f;

    if (denom > 100.0f) {
        float dqx = sqx[i1] - sqx[i0];
        float dqy = sqy[i1] - sqy[i0];
        a = (dpx * dqx + dpy * dqy) / denom;
        b = (dpx * dqy - dpy * dqx) / denom;
        float sc = hypotf(a, b);
        // Reject wildly unphysical scale/rotation hypotheses
        if (sc > 0.85f && sc < 1.18f) {
            tx = sqx[i0] - (a * spx[i0] - b * spy[i0]);
            ty = sqy[i0] - (b * spx[i0] + a * spy[i0]);
            esum = 0.0f;
            for (int k = 0; k < nv; ++k) {
                float ex = (a * spx[k] - b * spy[k] + tx) - sqx[k];
                float ey = (b * spx[k] + a * spy[k] + ty) - sqy[k];
                float e = hypotf(ex, ey);
                if (e < inlier_thr) {
                    cnt++;
                    esum += e;
                } else {
                    esum += inlier_thr;
                }
            }
        }
    }
    s_inl[tid] = cnt;
    s_err_sum[tid] = esum;
    s_ma[tid] = a; s_mb[tid] = b; s_mtx[tid] = tx; s_mty[tid] = ty;
    __syncthreads();

    // Thread 0 picks best hypothesis, runs closed-form LS refit on inliers, and computes B2 score
    if (tid == 0) {
        int best = 0;
        for (int t = 1; t < 256; ++t) {
            if (s_inl[t] > s_inl[best]
                || (s_inl[t] == s_inl[best] && s_err_sum[t] < s_err_sum[best])) {
                best = t;
            }
        }
        float ba = s_ma[best], bb = s_mb[best], btx = s_mtx[best], bty = s_mty[best];
        int binl = s_inl[best];

        if (binl >= 8) {
            // Closed-form 4-DOF Similarity LS refit on all inliers
            float mp_x = 0.0f, mp_y = 0.0f, mq_x = 0.0f, mq_y = 0.0f;
            int ninl = 0;
            for (int k = 0; k < nv; ++k) {
                float ex = (ba * spx[k] - bb * spy[k] + btx) - sqx[k];
                float ey = (bb * spx[k] + ba * spy[k] + bty) - sqy[k];
                if (hypotf(ex, ey) < inlier_thr * 1.25f) {
                    mp_x += spx[k]; mp_y += spy[k];
                    mq_x += sqx[k]; mq_y += sqy[k];
                    ninl++;
                }
            }
            if (ninl >= 8) {
                mp_x /= ninl; mp_y /= ninl;
                mq_x /= ninl; mq_y /= ninl;
                float num_a = 0.0f, num_b = 0.0f, den = 0.0f;
                for (int k = 0; k < nv; ++k) {
                    float ex = (ba * spx[k] - bb * spy[k] + btx) - sqx[k];
                    float ey = (bb * spx[k] + ba * spy[k] + bty) - sqy[k];
                    if (hypotf(ex, ey) < inlier_thr * 1.25f) {
                        float rx = spx[k] - mp_x;
                        float ry = spy[k] - mp_y;
                        float ux = sqx[k] - mq_x;
                        float uy = sqy[k] - mq_y;
                        num_a += rx * ux + ry * uy;
                        num_b += rx * uy - ry * ux;
                        den += rx * rx + ry * ry;
                    }
                }
                if (den > 1e-3f) {
                    ba = num_a / den;
                    bb = num_b / den;
                    btx = mq_x - (ba * mp_x - bb * mp_y);
                    bty = mq_y - (bb * mp_x + ba * mp_y);
                }
                binl = ninl;
            }
        } else {
            ba = 1.0f; bb = 0.0f; btx = 0.0f; bty = 0.0f;
        }

        // Mean displacement of 4 corners (scaled to full 1080p px)
        float csx[4] = {0.0f, (float)w0, 0.0f, (float)w0};
        float csy[4] = {0.0f, 0.0f, (float)h0, (float)h0};
        float cdisp = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float dx = (ba * csx[c] - bb * csy[c] + btx) - csx[c];
            float dy = (bb * csx[c] + ba * csy[c] + bty) - csy[c];
            cdisp += hypotf(dx, dy);
        }
        float cam_mag = 0.25f * cdisp * scale_to_full;

        // Per-point residual magnitudes (in full 1080p px) -> sort in-place (nv <= 576 -> ~0.03ms!)
        // Use simple shell sort on nv <= 640 elements right in shared memory (no extra kernel needed)
        float* res = spx;  // reuse shared memory buffer!
        for (int k = 0; k < nv; ++k) {
            float ex = (ba * spx[k] - bb * spy[k] + btx) - sqx[k];
            float ey = (bb * spx[k] + ba * spy[k] + bty) - sqy[k];
            res[k] = hypotf(ex, ey) * scale_to_full;
        }
        for (int gap = nv >> 1; gap > 0; gap >>= 1) {
            for (int i = gap; i < nv; ++i) {
                float tmp = res[i];
                int j = i;
                while (j >= gap && res[j - gap] > tmp) {
                    res[j] = res[j - gap];
                    j -= gap;
                }
                res[j] = tmp;
            }
        }
        int i85 = min(nv - 1, (int)(0.85f * (float)(nv - 1)));
        int i92 = min(nv - 1, (int)(0.92f * (float)(nv - 1)));
        float p85 = res[i85];
        float p92 = res[i92];
        float tsum = 0.0f;
        for (int k = 0; k <= i92; ++k) tsum += res[k];
        float tmean = tsum / (float)(i92 + 1);
        float b2_score = 0.45f * p85 + 0.35f * p92 + 0.20f * tmean;

        model_out[0] = ba;
        model_out[1] = bb;
        model_out[2] = btx;
        model_out[3] = bty;
        model_out[4] = cam_mag;
        model_out[5] = b2_score;
        model_out[6] = (float)nv;
        model_out[7] = (float)binl;
    }
}

// 5) GPU B1b Warped 8x8 denoised tile residual (per tile -> tiles_out[ty*tw + tx])
//    Grid: (tw, th), Block: (8, 8) -> 1 thread per pixel inside an 8x8 tile (4 blocks of 4x4).
extern "C" __global__ void warp_tile_residual_f32(
    const float* __restrict__ prev_l0, const float* __restrict__ cur_l0,
    int w, int h, int mx, int my, int tw, int th,
    const float* __restrict__ model_in,
    float* __restrict__ tiles_out) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    if (tx >= tw || ty >= th) return;

    float a = model_in[0];
    float b = model_in[1];
    float t_x = model_in[2];
    float t_y = model_in[3];
    float det = a * a + b * b;
    if (det < 1e-4f) { a = 1.0f; b = 0.0f; t_x = 0.0f; t_y = 0.0f; det = 1.0f; }
    float inv_det = 1.0f / det;

    int lx = threadIdx.x;  // 0..7
    int ly = threadIdx.y;  // 0..7
    int qx = mx + tx * 8 + lx;
    int qy = my + ty * 8 + ly;

    float dx = (float)qx - t_x;
    float dy = (float)qy - t_y;
    float px = ( a * dx + b * dy) * inv_det;
    float py = (-b * dx + a * dy) * inv_det;
    float diff = sample_bilinear(prev_l0, w, h, px, py) - cur_l0[qy * w + qx];

    // Reduce into 4 sub-blocks of 4x4 (box4 denoised)
    __shared__ float sb[4];
    int sub = (ly >> 2) * 2 + (lx >> 2);
    if (lx < 4 && ly == 0) sb[lx] = 0.0f;
    __syncthreads();
    atomicAdd(&sb[sub], diff);
    __syncthreads();
    if (lx == 0 && ly == 0) {
        float mean4 = 0.25f * (fabsf(sb[0]) + fabsf(sb[1]) + fabsf(sb[2]) + fabsf(sb[3])) / 16.0f;
        tiles_out[ty * tw + tx] = mean4;
    }
}

// 6) Finalize per-frame metrics into frame_log[frame_idx * 4 + {raw_diff, b1b_res, b2_score, cam_mag}]
//    Computes top-5% trimmed mean of tiles_out via 256-bin histogram on GPU (zero host sync!).
extern "C" __global__ void reduce_b1b_and_log(
    const float* __restrict__ tiles_in, int n_tiles,
    const float* __restrict__ model_in,
    const float* __restrict__ raw_diff_sum, int n_pix_l0,
    int do_b1b,
    float* __restrict__ frame_log, int frame_idx) {
    const int tid = threadIdx.x;
    __shared__ int hist[256];
    __shared__ float bin_sum[256];
    hist[tid] = 0;
    bin_sum[tid] = 0.0f;
    __syncthreads();

    if (do_b1b && n_tiles > 0) {
        // Bin tile values in [0, 32.0] with 0.125 gray-level resolution; >=32 goes to bin 255
        for (int i = tid; i < n_tiles; i += 256) {
            float v = tiles_in[i];
            int b = min(255, max(0, (int)(v * 8.0f)));
            atomicAdd(&hist[b], 1);
            atomicAdd(&bin_sum[b], v);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float b1b_res = 0.0f;
        if (do_b1b && n_tiles > 0) {
            int target = max(1, (int)(0.95f * (float)n_tiles));
            int acc_n = 0;
            float acc_s = 0.0f;
            for (int b = 0; b < 256; ++b) {
                int c = hist[b];
                if (c == 0) continue;
                if (acc_n + c <= target) {
                    acc_n += c;
                    acc_s += bin_sum[b];
                } else {
                    int rem = target - acc_n;
                    acc_n += rem;
                    acc_s += bin_sum[b] * ((float)rem / (float)c);
                    break;
                }
            }
            b1b_res = acc_s / (float)max(1, acc_n);
        }
        float raw_diff = raw_diff_sum[0] / (float)max(1, n_pix_l0);
        frame_log[frame_idx * 4 + 0] = raw_diff;
        frame_log[frame_idx * 4 + 1] = b1b_res;
        frame_log[frame_idx * 4 + 2] = model_in[5];  // b2_score
        frame_log[frame_idx * 4 + 3] = model_in[4];  // cam_mag
    }
}
