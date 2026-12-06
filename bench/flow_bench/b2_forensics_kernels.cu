// Zero-copy CUDA kernels for GPU Benchmark 2 (No-Reference Pseudo-60fps Forensics & Bad-Frame Catcher).
//
// Computes all 4 orthogonal channels S1..S4 directly from NVDEC NV12 (8-bit) or P010 (10-bit) Y planes
// with ZERO per-frame host sync:
//   - S1_sharp:      Motion-masked 3x3 Laplacian sharpness dip
//   - S2_part:       5x5 elliptical Top-Hat / Black-Hat small-particle energy dip (fused in shared mem!)
//   - S3_ghost:      Linear frame-blending / semi-transparent ghosting score
//   - S4_linear_dip: 3-frame sparse PyrLK 2nd-order flow acceleration + FB error p90
//                    (reuses the exact same 32x18 GPU PyrLK grid as B2_gpu dedupe!)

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

// 1a) NVDEC NV12 uint8 Y plane -> float32 [0, 255] at analysis resolution (e.g. 1920x1080 or native)
extern "C" __global__ void nv12_y_to_f32(
    const uint8_t* __restrict__ y_ptr, int y_pitch, int src_w, int src_h,
    float* __restrict__ dst, int dst_w, int dst_h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    if (src_w == dst_w && src_h == dst_h) {
        dst[y * dst_w + x] = (float)y_ptr[(size_t)y * (size_t)y_pitch + x];
        return;
    }

    // Box/area average downsample (preserves small bright particles & grain faithfully)
    float sx0 = ((float)x * (float)src_w) / (float)dst_w;
    float sx1 = ((float)(x + 1) * (float)src_w) / (float)dst_w;
    float sy0 = ((float)y * (float)src_h) / (float)dst_h;
    float sy1 = ((float)(y + 1) * (float)src_h) / (float)dst_h;
    int ix0 = max(0, (int)floorf(sx0));
    int ix1 = min(src_w, max(ix0 + 1, (int)ceilf(sx1)));
    int iy0 = max(0, (int)floorf(sy0));
    int iy1 = min(src_h, max(iy0 + 1, (int)ceilf(sy1)));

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
    dst[y * dst_w + x] = sum / (float)max(1, cnt);
}

// 1b) NVDEC P010/P016 uint16 Y plane (top 10 bits in 16-bit container) -> float32 [0, 255]
extern "C" __global__ void p010_y_to_f32(
    const uint16_t* __restrict__ y_ptr, int y_pitch_bytes, int src_w, int src_h,
    float* __restrict__ dst, int dst_w, int dst_h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    const float scale = 255.0f / 65535.0f;
    int pitch_u16 = y_pitch_bytes >> 1;

    if (src_w == dst_w && src_h == dst_h) {
        dst[y * dst_w + x] = (float)y_ptr[(size_t)y * (size_t)pitch_u16 + x] * scale;
        return;
    }

    float sx0 = ((float)x * (float)src_w) / (float)dst_w;
    float sx1 = ((float)(x + 1) * (float)src_w) / (float)dst_w;
    float sy0 = ((float)y * (float)src_h) / (float)dst_h;
    float sy1 = ((float)(y + 1) * (float)src_h) / (float)dst_h;
    int ix0 = max(0, (int)floorf(sx0));
    int ix1 = min(src_w, max(ix0 + 1, (int)ceilf(sx1)));
    int iy0 = max(0, (int)floorf(sy0));
    int iy1 = min(src_h, max(iy0 + 1, (int)ceilf(sy1)));

    int step_x = max(1, (ix1 - ix0) / 4);
    int step_y = max(1, (iy1 - iy0) / 4);
    float sum = 0.0f;
    int cnt = 0;
    for (int yy = iy0; yy < iy1; yy += step_y) {
        const uint16_t* row = y_ptr + (size_t)yy * (size_t)pitch_u16;
        for (int xx = ix0; xx < ix1; xx += step_x) {
            sum += (float)row[xx];
            cnt++;
        }
    }
    dst[y * dst_w + x] = (sum / (float)max(1, cnt)) * scale;
}

// 2) Single-pass fused 3x3 Laplacian + 5x5 Elliptical Top-Hat & Black-Hat in shared memory!
//    Block: (16, 16), Grid: ((W+15)/16, (H+15)/16)
//    Shared memory:
//      s_y[24][24]   : input tile with 4-pixel halo (needed for 2 cascaded 5x5 morph passes)
//      s_er[20][20]  : 5x5 elliptical erosion of s_y (with 2-pixel halo for closing/opening)
//      s_di[20][20]  : 5x5 elliptical dilation of s_y
//    Exact match to cv2.MORPH_ELLIPSE (5,5):
//      row -2: dx in {-1, 0, +1}
//      row -1: dx in {-2, -1, 0, +1, +2}
//      row  0: dx in {-2, -1, 0, +1, +2}
//      row +1: dx in {-2, -1, 0, +1, +2}
//      row +2: dx in {-1, 0, +1}
extern "C" __global__ void fused_lap_tophat_f32(
    const float* __restrict__ y_in,
    float* __restrict__ lap_out,
    float* __restrict__ th_out,
    int W, int H) {
    __shared__ float s_y[24][24];
    __shared__ float s_er[20][20];
    __shared__ float s_di[20][20];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int bx = blockIdx.x * 16;
    const int by = blockIdx.y * 16;

    // Load 24x24 = 576 pixels cooperatively using 256 threads (3 iterations max)
    for (int i = tid; i < 576; i += 256) {
        int ly = i / 24;
        int lx = i % 24;
        int gx = min(max(bx + lx - 4, 0), W - 1);
        int gy = min(max(by + ly - 4, 0), H - 1);
        s_y[ly][lx] = y_in[gy * W + gx];
    }
    __syncthreads();

    // Pass 1: 20x20 = 400 pixels -> 5x5 elliptical erode & dilate
    for (int i = tid; i < 400; i += 256) {
        int ey = i / 20;
        int ex = i % 20;
        int cy = ey + 2;
        int cx = ex + 2;
        float mn = 1e9f;
        float mx = -1e9f;

        #pragma unroll
        for (int dy = -2; dy <= 2; ++dy) {
            int dx_lim = (dy == -2 || dy == 2) ? 1 : 2;
            for (int dx = -dx_lim; dx <= dx_lim; ++dx) {
                float v = s_y[cy + dy][cx + dx];
                mn = fminf(mn, v);
                mx = fmaxf(mx, v);
            }
        }
        s_er[ey][ex] = mn;
        s_di[ey][ex] = mx;
    }
    __syncthreads();

    const int gx = bx + tx;
    const int gy = by + ty;
    if (gx >= W || gy >= H) return;

    // Pass 2: 16x16 output -> 3x3 Laplacian + Top-Hat & Black-Hat
    const int sy = ty + 4;
    const int sx = tx + 4;
    const float vc = s_y[sy][sx];

    // OpenCV cv2.Laplacian(ksize=3) uses 2 * (top + bot + left + right - 4 * center)
    float lap = fabsf(2.0f * (s_y[sy - 1][sx] + s_y[sy + 1][sx]
                            + s_y[sy][sx - 1] + s_y[sy][sx + 1] - 4.0f * vc));

    const int my = ty + 2;
    const int mx = tx + 2;
    float open_v = -1e9f;  // dilate(erode(Y))
    float close_v = 1e9f;  // erode(dilate(Y))
    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        int dx_lim = (dy == -2 || dy == 2) ? 1 : 2;
        for (int dx = -dx_lim; dx <= dx_lim; ++dx) {
            open_v = fmaxf(open_v, s_er[my + dy][mx + dx]);
            close_v = fminf(close_v, s_di[my + dy][mx + dx]);
        }
    }
    float wth = fmaxf(0.0f, vc - open_v);
    float bth = fmaxf(0.0f, close_v - vc);
    float th = fmaxf(wth, bth);

    const int out_idx = gy * W + gx;
    lap_out[out_idx] = lap;
    th_out[out_idx] = th;
}

// 3) Single-pass fused 3-frame reduction for S1, S2, S3 -> 14 float accumulators per frame!
//    Layout of out_accum[0..13] (MUST be zeroed before launch):
//      [0]  mot_cnt      (two_diff >= 8.0)
//      [1]  lp_sum       (Laplacian prev in mot)
//      [2]  lc_sum       (Laplacian curr in mot)
//      [3]  ln_sum       (Laplacian next in mot)
//      [4]  p_cnt        (mot & (Tp>=10 || Tc>=10 || Tn>=10))
//      [5]  ep_sum       (TopHat prev in p_union)
//      [6]  ec_sum       (TopHat curr in p_union)
//      [7]  en_sum       (TopHat next in p_union)
//      [8]  tp_mot_sum   (TopHat prev in mot, fallback)
//      [9]  tc_mot_sum   (TopHat curr in mot, fallback)
//      [10] tn_mot_sum   (TopHat next in mot, fallback)
//      [11] big_cnt      (two_diff >= 18.0)
//      [12] blend_sum    (blend_sim in big)
//      [13] reserved (filled by S4 kernel!)
extern "C" __global__ void reduce_s1_s2_s3_f32(
    const float* __restrict__ yp, const float* __restrict__ yc, const float* __restrict__ yn,
    const float* __restrict__ lp, const float* __restrict__ lc, const float* __restrict__ ln,
    const float* __restrict__ tp, const float* __restrict__ tc, const float* __restrict__ tn,
    int N_pix,
    float* __restrict__ out_accum) {
    // Grid-stride loop: each thread accumulates locally across multiple pixels, then 1 block reduction!
    float a[13];
    #pragma unroll
    for (int k = 0; k < 13; ++k) a[k] = 0.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < N_pix; idx += stride) {
        const float vp = yp[idx];
        const float vn = yn[idx];
        const float two_diff = fabsf(vn - vp);
        if (two_diff >= 8.0f) {
            a[0] += 1.0f;
            a[1] += lp[idx];
            a[2] += lc[idx];
            a[3] += ln[idx];

            const float vtp = tp[idx];
            const float vtc = tc[idx];
            const float vtn = tn[idx];
            a[8] += vtp;
            a[9] += vtc;
            a[10] += vtn;

            if (vtp >= 10.0f || vtc >= 10.0f || vtn >= 10.0f) {
                a[4] += 1.0f;
                a[5] += vtp;
                a[6] += vtc;
                a[7] += vtn;
            }

            if (two_diff >= 18.0f) {
                const float vc = yc[idx];
                const float mid_err = fabsf(vc - 0.5f * (vp + vn));
                float bsim = 1.0f - 2.0f * mid_err / fmaxf(two_diff, 1.0f);
                bsim = fminf(fmaxf(bsim, 0.0f), 1.0f);
                a[11] += 1.0f;
                a[12] += bsim;
            }
        }
    }

    // Warp shuffle reduction + shared memory reduction across 256 threads
    __shared__ float smem[13][8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        float v = a[k];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem[k][warp] = v;
    }
    __syncthreads();

    if (tid < 13) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[tid][w];
        if (total != 0.0f) {
            atomicAdd(&out_accum[tid], total);
        }
    }
}

// 4) 2x box downsample for PyrLK pyramid (1920x1080 -> 960x540 -> 480x270 -> 240x135)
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
    dst[y * dw + x] = 0.25f * (src[sy * sw + sx] + src[sy * sw + sx1]
                             + src[sy1 * sw + sx] + src[sy1 * sw + sx1]);
}

// 5) GPU 3-level Pyramidal Lucas-Kanade sparse flow + FB error output for BOTH B2_gpu dedupe AND S4 forensics!
//    Grid: (cols * rows, 1, 1), Block: (256, 1, 1)
//    Outputs per point into pts_out[pid * 6 + {0:px, 1:py, 2:qx, 3:qy, 4:ok, 5:fb_err}]
extern "C" __global__ void pyrlk_track_fb_ext(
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
    const float base_x = (0.06f + 0.88f * ((float)pc / (float)max(1, cols - 1))) * (float)(w0 - 1);
    const float base_y = (0.06f + 0.88f * ((float)pr / (float)max(1, rows - 1))) * (float)(h0 - 1);

    const bool active = (tid < 225);
    const int ox = active ? ((tid % 15) - 7) : 0;
    const int oy = active ? ((tid / 15) - 7) : 0;

    __shared__ float s_buf[5][256];
    __shared__ float s_u, s_v, s_ok;
    __shared__ float s_gxx, s_gxy, s_gyy, s_det;

    if (tid == 0) {
        s_u = 0.0f; s_v = 0.0f; s_ok = 1.0f;
    }
    __syncthreads();

    // Texture check at L0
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
            pts_out[pid * 6 + 0] = base_x;
            pts_out[pid * 6 + 1] = base_y;
            pts_out[pid * 6 + 2] = base_x;
            pts_out[pid * 6 + 3] = base_y;
            pts_out[pid * 6 + 4] = 0.0f;
            pts_out[pid * 6 + 5] = 0.0f;
        }
    }
    __syncthreads();
    if (s_ok < 0.5f) return;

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

        if (tid == 0 && lvl < 2) { s_u *= 2.0f; s_v *= 2.0f; }
        __syncthreads();

        float tval = 0.0f, ix = 0.0f, iy = 0.0f;
        if (active) {
            float x = lx + (float)ox;
            float y = ly + (float)oy;
            tval = sample_bilinear(P, W, H, x, y);
            ix = 0.5f * (sample_bilinear(P, W, H, x + 1.0f, y) - sample_bilinear(P, W, H, x - 1.0f, y));
            iy = 0.5f * (sample_bilinear(P, W, H, x, y + 1.0f) - sample_bilinear(P, W, H, x, y - 1.0f));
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
                s_u += fminf(fmaxf(du, -8.0f), 8.0f);
                s_v += fminf(fmaxf(dv, -8.0f), 8.0f);
            }
            __syncthreads();
        }
    }

    float qx = base_x + s_u;
    float qy = base_y + s_v;
    if (qx < 8.0f || qx > (float)(w0 - 9) || qy < 8.0f || qy > (float)(h0 - 9)) {
        if (tid == 0) {
            pts_out[pid * 6 + 0] = base_x;
            pts_out[pid * 6 + 1] = base_y;
            pts_out[pid * 6 + 2] = qx;
            pts_out[pid * 6 + 3] = qy;
            pts_out[pid * 6 + 4] = 0.0f;
            pts_out[pid * 6 + 5] = 10.0f;
        }
        return;
    }

    // Backward verification at L0
    __shared__ float s_ub, s_vb;
    if (tid == 0) { s_ub = -s_u; s_vb = -s_v; }
    __syncthreads();

    float cval = 0.0f, cix = 0.0f, ciy = 0.0f;
    if (active) {
        float x = qx + (float)ox;
        float y = qy + (float)oy;
        cval = sample_bilinear(c0, w0, h0, x, y);
        cix = 0.5f * (sample_bilinear(c0, w0, h0, x + 1.0f, y) - sample_bilinear(c0, w0, h0, x - 1.0f, y));
        ciy = 0.5f * (sample_bilinear(c0, w0, h0, x, y + 1.0f) - sample_bilinear(c0, w0, h0, x, y - 1.0f));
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
        // Keep all well-textured points (do NOT drop high-FB points so S4 sees true FB inconsistency!)
        float ok = (s_det >= 1e-2f && isfinite(fb)) ? 1.0f : 0.0f;
        pts_out[pid * 6 + 0] = base_x;
        pts_out[pid * 6 + 1] = base_y;
        pts_out[pid * 6 + 2] = qx;
        pts_out[pid * 6 + 3] = qy;
        pts_out[pid * 6 + 4] = ok;
        pts_out[pid * 6 + 5] = fminf(fb, 20.0f);
    }
}

// 6) Single-block S4_accel p90 kernel on GPU using 256-bin parallel histograms (O(1), supports any grid size!).
//    Compares flow(t-1 -> t) [pts_prev] against flow(t -> t+1) [pts_next] on the regular grid
//    by bilinear lookup of pts_next at each tracked point's landing coordinate (qx, qy) in frame t.
//    Writes s4_accel[t] into out_s4_slot[0] (= stats_log[t * 14 + 13]).
extern "C" __global__ void compute_s4_sparse_accel_p90(
    const float* __restrict__ pts_prev,  // [n_pts * 6] flow t-1 -> t
    const float* __restrict__ pts_next,  // [n_pts * 6] flow t -> t+1
    int cols, int rows, int w0, int h0,
    float min_spd,
    float* __restrict__ out_s4_slot) {
    const int tid = threadIdx.x;
    const int n_pts = cols * rows;

    // 256 bins covering [0.0, 2.56] -> bin width = 0.01
    __shared__ int h_acc[256];
    __shared__ int h_fb[256];
    __shared__ int s_cnt;

    h_acc[tid] = 0;
    h_fb[tid] = 0;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const float x_min = 0.06f * (float)(w0 - 1);
    const float y_min = 0.06f * (float)(h0 - 1);
    const float x_step = (0.88f * (float)(w0 - 1)) / (float)max(1, cols - 1);
    const float y_step = (0.88f * (float)(h0 - 1)) / (float)max(1, rows - 1);

    for (int pid = tid; pid < n_pts; pid += blockDim.x) {
        if (pts_prev[pid * 6 + 4] < 0.5f) continue;

        float px = pts_prev[pid * 6 + 0];
        float py = pts_prev[pid * 6 + 1];
        float qx = pts_prev[pid * 6 + 2];
        float qy = pts_prev[pid * 6 + 3];
        float up = qx - px;
        float vp = qy - py;
        float fbp = pts_prev[pid * 6 + 5];

        float fc = (qx - x_min) / x_step;
        float fr = (qy - y_min) / y_step;
        int c0 = (int)floorf(fc);
        int r0 = (int)floorf(fr);
        if (c0 < 0 || c0 >= cols - 1 || r0 < 0 || r0 >= rows - 1) continue;

        float wc = fc - (float)c0;
        float wr = fr - (float)r0;

        int ids[4] = {
            r0 * cols + c0,
            r0 * cols + (c0 + 1),
            (r0 + 1) * cols + c0,
            (r0 + 1) * cols + (c0 + 1)
        };
        float ws[4] = {
            (1.0f - wc) * (1.0f - wr),
            wc * (1.0f - wr),
            (1.0f - wc) * wr,
            wc * wr
        };

        float un = 0.0f, vn = 0.0f, fbn = 0.0f, wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = ids[k];
            if (pts_next[j * 6 + 4] > 0.5f) {
                float w = ws[k];
                un += w * (pts_next[j * 6 + 2] - pts_next[j * 6 + 0]);
                vn += w * (pts_next[j * 6 + 3] - pts_next[j * 6 + 1]);
                fbn += w * pts_next[j * 6 + 5];
                wsum += w;
            }
        }
        if (wsum < 0.25f) continue;
        un /= wsum;
        vn /= wsum;
        fbn /= wsum;

        float spd = 0.5f * (hypotf(up, vp) + hypotf(un, vn));
        if (spd < min_spd) continue;

        // Normalized acceleration & FB inconsistency (clamped to [0, 2.55] for 256-bin histogram)
        float acc_norm = fminf(hypotf(un - up, vn - vp) / (spd + 0.5f), 2.55f);
        float fb_norm = fminf((0.5f * (fbp + fbn)) / (spd + 0.5f), 2.55f);

        int ba = min(255, max(0, (int)(acc_norm * 100.0f + 0.5f)));
        int bf = min(255, max(0, (int)(fb_norm * 100.0f + 0.5f)));
        atomicAdd(&h_acc[ba], 1);
        atomicAdd(&h_fb[bf], 1);
        atomicAdd(&s_cnt, 1);
    }
    __syncthreads();

    if (tid == 0) {
        int m = s_cnt;
        if (m < 12) {
            out_s4_slot[0] = 0.0f;
            return;
        }
        int target = (int)(0.88f * (float)(m - 1));
        int cum_a = 0, cum_f = 0;
        float qa = 0.0f, qf = 0.0f;
        bool fa = false, ff = false;
        for (int b = 0; b < 256; ++b) {
            cum_a += h_acc[b];
            if (!fa && cum_a > target) { qa = (float)b * 0.01f; fa = true; }
            cum_f += h_fb[b];
            if (!ff && cum_f > target) { qf = (float)b * 0.01f; ff = true; }
            if (fa && ff) break;
        }
        out_s4_slot[0] = 0.6f * qa + 0.4f * qf;
    }
}
