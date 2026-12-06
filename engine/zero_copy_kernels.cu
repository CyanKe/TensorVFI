#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void init_rife_static(float* input, int height, int width) {
    const int plane = height * width;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const int x = idx % width;
    const int y = idx / width;
    const float inv_w = 1.0f / (width - 1);
    const float inv_h = 1.0f / (height - 1);
    input[6 * plane + idx] = 0.5f;
    input[7 * plane + idx] = 2.0f * x * inv_w - 1.0f;
    input[8 * plane + idx] = 2.0f * y * inv_h - 1.0f;
    input[9 * plane + idx] = 2.0f * inv_w;
    input[10 * plane + idx] = 2.0f * inv_h;
}

__device__ __forceinline__ unsigned char clamp_u8(float value) {
    // 必须四舍五入：直接强转是截断，平均会吃掉 0.5 个码值，
    // 插值帧就会比原帧暗半个码值（色阶断层 / 交替闪烁的来源）。
    return (unsigned char)__float2int_rn(min(255.0f, max(0.0f, value)));
}

__device__ __forceinline__ float clamp01(float value) {
    return min(1.0f, max(0.0f, value));
}

__device__ __forceinline__ float clamp_range(float value, float low, float high) {
    return min(high, max(low, value));
}

/* Convert R'G'B' in [0,1] to Y'CbCr with selectable matrix and range. */
__device__ __forceinline__ void rgb_to_yuv_params(
    float r, float g, float b, float kr, float kb, int full_range, float maxv,
    float& yy, float& uu, float& vv) {
    const float kg = 1.0f - kr - kb;
    const float y = kr * r + kg * g + kb * b;
    const float u = (b - y) / (2.0f * (1.0f - kb));
    const float v = (r - y) / (2.0f * (1.0f - kr));
    const bool ten_bit = maxv > 255.0f;
    float y_offset = ten_bit ? 64.0f : 16.0f;
    float y_scale = ten_bit ? 876.0f : 219.0f;
    float c_offset = ten_bit ? 512.0f : 128.0f;
    float c_scale = ten_bit ? 896.0f : 224.0f;
    if (full_range) {
        y_offset = 0.0f;
        y_scale = maxv;
        c_offset = ten_bit ? 512.0f : 128.0f;
        c_scale = maxv;
    }
    yy = y_offset + y_scale * y;
    uu = c_offset + c_scale * u;
    vv = c_offset + c_scale * v;
}

/* Convert Y'CbCr with selectable matrix and range to R'G'B' in [0,1]. */
__device__ __forceinline__ void yuv_to_rgb_params(
    float y, float u, float v, float kr, float kb,
    float& r, float& g, float& b) {
    r = y + 2.0f * (1.0f - kr) * v;
    b = y + 2.0f * (1.0f - kb) * u;
    g = (y - kr * r - kb * b) / (1.0f - kr - kb);
}

/* NVDEC NV12 (8-bit) -> planar RGB float for RIFE. */
extern "C" __global__ void nv12_to_rgb_float(
    float* input,
    const unsigned char* y_plane,
    const unsigned char* uv_plane,
    int width, int height, int padded_width, int padded_height,
    int y_pitch, int uv_pitch, float kr, float kb, int full_range,
    int dst_plane_offset) {
    const int plane = padded_height * padded_width;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const int x = idx % padded_width;
    const int y = idx / padded_width;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (x < width && y < height) {
        float Y = y_plane[y * y_pitch + x];
        const int uv_index = (y >> 1) * uv_pitch + (x & ~1);
        float U = uv_plane[uv_index];
        float V = uv_plane[uv_index + 1];
        if (full_range) {
            Y *= 1.0f / 255.0f;
            U = (U - 128.0f) / 255.0f;
            V = (V - 128.0f) / 255.0f;
        } else {
            Y = (Y - 16.0f) / 219.0f;
            U = (U - 128.0f) / 224.0f;
            V = (V - 128.0f) / 224.0f;
        }
        yuv_to_rgb_params(Y, U, V, kr, kb, r, g, b);
        r = clamp01(r);
        g = clamp01(g);
        b = clamp01(b);
    }
    input[(dst_plane_offset + 0) * plane + idx] = r;
    input[(dst_plane_offset + 1) * plane + idx] = g;
    input[(dst_plane_offset + 2) * plane + idx] = b;
}

/* NVDEC P016 (10-bit, MSB-aligned) -> planar RGB float for RIFE. */
extern "C" __global__ void p016_to_rgb_float(
    float* input,
    const unsigned short* y_plane,
    const unsigned short* uv_plane,
    int width, int height, int padded_width, int padded_height,
    int y_pitch, int uv_pitch, float kr, float kb, int full_range,
    int dst_plane_offset) {
    const int plane = padded_height * padded_width;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const int x = idx % padded_width;
    const int y = idx / padded_width;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (x < width && y < height) {
        float Y = (float)(y_plane[y * y_pitch + x] >> 6);
        const int uv_index = (y >> 1) * uv_pitch + (x & ~1);
        float U = (float)(uv_plane[uv_index] >> 6);
        float V = (float)(uv_plane[uv_index + 1] >> 6);
        if (full_range) {
            Y /= 1023.0f;
            U = (U - 512.0f) / 1023.0f;
            V = (V - 512.0f) / 1023.0f;
        } else {
            Y = (Y - 64.0f) / 876.0f;
            U = (U - 512.0f) / 896.0f;
            V = (V - 512.0f) / 896.0f;
        }
        yuv_to_rgb_params(Y, U, V, kr, kb, r, g, b);
        r = clamp01(r);
        g = clamp01(g);
        b = clamp01(b);
    }
    input[(dst_plane_offset + 0) * plane + idx] = r;
    input[(dst_plane_offset + 1) * plane + idx] = g;
    input[(dst_plane_offset + 2) * plane + idx] = b;
}

/* RIFE RGB float -> NV12 with selectable matrix and range. */
extern "C" __global__ void rgbf_to_nv12(
    unsigned char* nv12, const float* image,
    int width, int height, int padded_width, int padded_height,
    float kr, float kb, int full_range) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= (width >> 1) || cy >= (height >> 1)) return;

    const int plane = padded_height * padded_width;
    const int x = cx << 1;
    const int y = cy << 1;
    unsigned char y_values[4];
    float rsum = 0.0f, gsum = 0.0f, bsum = 0.0f;
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col) {
            const int src = (y + row) * padded_width + x + col;
            const float rv = clamp01(image[0 * plane + src]);
            const float gv = clamp01(image[1 * plane + src]);
            const float bv = clamp01(image[2 * plane + src]);
            float yy, uu, vv;
            rgb_to_yuv_params(rv, gv, bv, kr, kb, full_range, 255.0f, yy, uu, vv);
            y_values[row * 2 + col] = clamp_u8(yy);
            rsum += rv;
            gsum += gv;
            bsum += bv;
        }
    }
    nv12[(y + 0) * width + x + 0] = y_values[0];
    nv12[(y + 0) * width + x + 1] = y_values[1];
    nv12[(y + 1) * width + x + 0] = y_values[2];
    nv12[(y + 1) * width + x + 1] = y_values[3];

    const float avg_r = rsum * 0.25f;
    const float avg_g = gsum * 0.25f;
    const float avg_b = bsum * 0.25f;
    float uu, vv, unused;
    rgb_to_yuv_params(avg_r, avg_g, avg_b, kr, kb, full_range, 255.0f,
                      unused, uu, vv);
    const int uv_offset = width * height + cy * width + x;
    nv12[uv_offset + 0] = clamp_u8(uu);
    nv12[uv_offset + 1] = clamp_u8(vv);
}

/* RIFE RGB float -> P010 (10-bit, MSB-aligned) for HEVC/AV1 Main10. */
extern "C" __global__ void rgbf_to_p010(
    unsigned short* p010, const float* image,
    int width, int height, int padded_width, int padded_height,
    float kr, float kb, int full_range) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= (width >> 1) || cy >= (height >> 1)) return;

    const int plane = padded_height * padded_width;
    const int x = cx << 1;
    const int y = cy << 1;
    unsigned short y_values[4];
    float rsum = 0.0f, gsum = 0.0f, bsum = 0.0f;
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col) {
            const int src = (y + row) * padded_width + x + col;
            const float rv = clamp01(image[0 * plane + src]);
            const float gv = clamp01(image[1 * plane + src]);
            const float bv = clamp01(image[2 * plane + src]);
            float yy, uu, vv;
            rgb_to_yuv_params(rv, gv, bv, kr, kb, full_range, 1023.0f, yy, uu, vv);
            y_values[row * 2 + col] =
                (unsigned short)((unsigned int)__float2int_rn(clamp_range(yy, 0.0f, 1023.0f)) << 6);
            rsum += rv;
            gsum += gv;
            bsum += bv;
        }
    }
    p010[(y + 0) * width + x + 0] = y_values[0];
    p010[(y + 0) * width + x + 1] = y_values[1];
    p010[(y + 1) * width + x + 0] = y_values[2];
    p010[(y + 1) * width + x + 1] = y_values[3];

    const float avg_r = rsum * 0.25f;
    const float avg_g = gsum * 0.25f;
    const float avg_b = bsum * 0.25f;
    float uu, vv, unused;
    rgb_to_yuv_params(avg_r, avg_g, avg_b, kr, kb, full_range, 1023.0f,
                      unused, uu, vv);
    const int uv_offset = width * height + cy * width + x;
    p010[uv_offset + 0] =
        (unsigned short)((unsigned int)__float2int_rn(clamp_range(uu, 0.0f, 1023.0f)) << 6);
    p010[uv_offset + 1] =
        (unsigned short)((unsigned int)__float2int_rn(clamp_range(vv, 0.0f, 1023.0f)) << 6);

}

/* NVDEC NV12 (8-bit) -> contiguous P010 (10-bit, MSB-aligned) for 10-bit NVENC.
 * Matches nv12_to_rgb_float + rgbf_to_p010 scaling exactly so original and
 * interpolated frames have zero luma/chroma offset in both TV and PC range. */
extern "C" __global__ void nv12_to_p010(
    unsigned short* p010,
    const unsigned char* y_plane,
    const unsigned char* uv_plane,
    int width, int height, int y_pitch, int uv_pitch, int full_range) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= (width >> 1) || cy >= (height >> 1)) return;

    const int x = cx << 1;
    const int y = cy << 1;
    if (!full_range) {
        // TV range: 10-bit [64..940]/[64..960] == 4 * 8-bit [16..235]/[16..240];
        // P010 MSB-aligned is (val8 << 2) << 6 == val8 << 8.
        p010[(y + 0) * width + x + 0] = (unsigned short)y_plane[(y + 0) * y_pitch + x + 0] << 8;
        p010[(y + 0) * width + x + 1] = (unsigned short)y_plane[(y + 0) * y_pitch + x + 1] << 8;
        p010[(y + 1) * width + x + 0] = (unsigned short)y_plane[(y + 1) * y_pitch + x + 0] << 8;
        p010[(y + 1) * width + x + 1] = (unsigned short)y_plane[(y + 1) * y_pitch + x + 1] << 8;
        const int src_uv = cy * uv_pitch + x;
        const int dst_uv = width * height + cy * width + x;
        p010[dst_uv + 0] = (unsigned short)uv_plane[src_uv + 0] << 8;
        p010[dst_uv + 1] = (unsigned short)uv_plane[src_uv + 1] << 8;
    } else {
        const float k = 1023.0f / 255.0f;
        for (int row = 0; row < 2; ++row) {
            for (int col = 0; col < 2; ++col) {
                const float y10 = (float)y_plane[(y + row) * y_pitch + x + col] * k;
                p010[(y + row) * width + x + col] =
                    (unsigned short)((unsigned int)__float2int_rn(clamp_range(y10, 0.0f, 1023.0f)) << 6);
            }
        }
        const int src_uv = cy * uv_pitch + x;
        const int dst_uv = width * height + cy * width + x;
        const float u10 = 512.0f + ((float)uv_plane[src_uv + 0] - 128.0f) * k;
        const float v10 = 512.0f + ((float)uv_plane[src_uv + 1] - 128.0f) * k;
        p010[dst_uv + 0] =
            (unsigned short)((unsigned int)__float2int_rn(clamp_range(u10, 0.0f, 1023.0f)) << 6);
        p010[dst_uv + 1] =
            (unsigned short)((unsigned int)__float2int_rn(clamp_range(v10, 0.0f, 1023.0f)) << 6);
    }
}

// 设置 RIFE 的 timestep（输入张量通道 6）。原来是 init_rife_static 写死的 0.5，
// 按调度表插值时需要逐帧变化，所以单独做成内核（cupy 的 .fill 会触发 JIT 编译，缺头文件）。
extern "C" __global__ void set_timestep(float* input, int plane, float t) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    input[6 * plane + idx] = t;
}

// 采样计算两帧 UV 平面的平均绝对差（|ΔU| + |ΔV| 累加到一个累加器）。
// width/height 传的是**色度**尺寸（亮度的一半）。NV12 的 UV 是交错的：
// 每个 (U,V) 占 2 字节，所以 x 方向要乘 2。
extern "C" __global__ void uv_absdiff_u8(
    const unsigned char* cur, int cur_pitch,
    const unsigned char* ref, int ref_pitch,
    int width, int height, int step, unsigned long long* acc) {
    const int w = width / step, h = height / step;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    const int x = (idx % w) * step;
    const int y = (idx / w) * step;
    const size_t off = (size_t)y * cur_pitch + 2 * x;
    const size_t offr = (size_t)y * ref_pitch + 2 * x;
    const int du = (int)cur[off] - (int)ref[offr];
    const int dv = (int)cur[off + 1] - (int)ref[offr + 1];
    atomicAdd(acc, (unsigned long long)((du < 0 ? -du : du) + (dv < 0 ? -dv : dv)));
}

// P010：UV 每个通道占一个 unsigned short（MSB 对齐），右移 6 位还原 10-bit
extern "C" __global__ void uv_absdiff_u16(
    const unsigned short* cur, int cur_pitch,
    const unsigned short* ref, int ref_pitch,
    int width, int height, int step, unsigned long long* acc) {
    const int w = width / step, h = height / step;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    const int x = (idx % w) * step;
    const int y = (idx / w) * step;
    const size_t off = (size_t)y * cur_pitch + 2 * x;
    const size_t offr = (size_t)y * ref_pitch + 2 * x;
    const int du = (int)(cur[off] >> 6) - (int)(ref[offr] >> 6);
    const int dv = (int)(cur[off + 1] >> 6) - (int)(ref[offr + 1] >> 6);
    atomicAdd(acc, (unsigned long long)((du < 0 ? -du : du) + (dv < 0 ? -dv : dv)));
}

// 全分辨率 32x32 分块多特征统计核（每 block 8x8=64 线程，每线程处理一个 4x4 子块）。
// 单遍扫描同时产出：
//   out[0]: Σ|cur - prev|                         （全图绝对差总和）
//   out[1]: Σ(cur - prev)                         （全图带符号差总和，two's complement int64）
//   out[2]: Σ_{8x8} |Σ_{p∈8x8}(cur - prev)|       （8x8 去噪块绝对差总和，压制 DCT AC 噪声）
//   out[3]: Σ_{4x4} |Σ_{p∈4x4}(cur - prev)|       （4x4 去噪块绝对差总和）
//   out[4]: max_{32x32}(tile_box4_prev * 1000)    （局部最强 32x32 块去噪差 ×1000）
//   out[5]: max_{32x32}(tile_box4_anchor * 1000)  （相对锚点帧的最强 32x32 块差 ×1000）
//   out[6]: Σ_{4x4} |Σ_{p∈4x4}(cur - anchor)|     （相对锚点帧的 4x4 去噪差总和）
//   out[7]: total_valid_pixels                    （有效像素总数）
// anchor 可传 nullptr（渲染期只需 cur vs prev 时跳过锚点读取）。
template <typename T, int SHIFT>
__device__ __forceinline__ void y_tile_stats_impl(
    const T* cur, int cur_pitch,
    const T* prev, int prev_pitch,
    const T* anchor, int anchor_pitch,
    int width, int height,
    unsigned long long* out) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 8 + tx;
    const int cx = blockIdx.x * 32 + tx * 4;
    const int cy = blockIdx.y * 32 + ty * 4;

    int raw_abs = 0;
    int signed_p = 0;
    int signed_a = 0;
    int cnt = 0;
    const bool has_anchor = (anchor != nullptr);

    #pragma unroll
    for (int dy = 0; dy < 4; ++dy) {
        const int y = cy + dy;
        if (y >= height) continue;
        const size_t row_c = (size_t)y * cur_pitch;
        const size_t row_p = (size_t)y * prev_pitch;
        const size_t row_a = has_anchor ? (size_t)y * anchor_pitch : 0;
        #pragma unroll
        for (int dx = 0; dx < 4; ++dx) {
            const int x = cx + dx;
            if (x >= width) continue;
            const int c = (int)(cur[row_c + x] >> SHIFT);
            const int p = (int)(prev[row_p + x] >> SHIFT);
            const int dp = c - p;
            raw_abs += dp < 0 ? -dp : dp;
            signed_p += dp;
            if (has_anchor) {
                const int a = (int)(anchor[row_a + x] >> SHIFT);
                signed_a += (c - a);
            }
            cnt += 1;
        }
    }

    __shared__ int s_raw[64];
    __shared__ int s_sig[64];
    __shared__ int s_b4p[64];
    __shared__ int s_b4a[64];
    __shared__ int s_b8p[64];
    __shared__ int s_cnt[64];

    s_raw[tid] = raw_abs;
    s_sig[tid] = signed_p;
    s_b4p[tid] = signed_p < 0 ? -signed_p : signed_p;
    s_b4a[tid] = signed_a < 0 ? -signed_a : signed_a;
    s_cnt[tid] = cnt;
    __syncthreads();

    if ((tx & 1) == 0 && (ty & 1) == 0) {
        const int sum8 = s_sig[tid] + s_sig[tid + 1]
                       + s_sig[tid + 8] + s_sig[tid + 9];
        s_b8p[tid] = sum8 < 0 ? -sum8 : sum8;
    } else {
        s_b8p[tid] = 0;
    }
    __syncthreads();

    #pragma unroll
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_raw[tid] += s_raw[tid + stride];
            s_sig[tid] += s_sig[tid + stride];
            s_b4p[tid] += s_b4p[tid + stride];
            s_b4a[tid] += s_b4a[tid + stride];
            s_b8p[tid] += s_b8p[tid + stride];
            s_cnt[tid] += s_cnt[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0 && s_cnt[0] > 0) {
        const int tile_cnt = s_cnt[0];
        atomicAdd(&out[0], (unsigned long long)s_raw[0]);
        atomicAdd(&out[1], (unsigned long long)(long long)s_sig[0]);
        atomicAdd(&out[2], (unsigned long long)s_b8p[0]);
        atomicAdd(&out[3], (unsigned long long)s_b4p[0]);
        atomicAdd(&out[6], (unsigned long long)s_b4a[0]);
        atomicAdd(&out[7], (unsigned long long)tile_cnt);

        if (tile_cnt >= 256 || width < 32 || height < 32) {
            const unsigned long long mp = (unsigned long long)__float2ull_rn(
                ((float)s_b4p[0] / (float)tile_cnt) * 1000.0f);
            atomicMax(&out[4], mp);
            if (has_anchor) {
                const unsigned long long ma = (unsigned long long)__float2ull_rn(
                    ((float)s_b4a[0] / (float)tile_cnt) * 1000.0f);
                atomicMax(&out[5], ma);
            }
        }
    }
}

extern "C" __global__ void y_tile_stats_u8(
    const unsigned char* cur, int cur_pitch,
    const unsigned char* prev, int prev_pitch,
    const unsigned char* anchor, int anchor_pitch,
    int width, int height,
    unsigned long long* out) {
    y_tile_stats_impl<unsigned char, 0>(
        cur, cur_pitch, prev, prev_pitch, anchor, anchor_pitch,
        width, height, out);
}

extern "C" __global__ void y_tile_stats_u16(
    const unsigned short* cur, int cur_pitch,
    const unsigned short* prev, int prev_pitch,
    const unsigned short* anchor, int anchor_pitch,
    int width, int height,
    unsigned long long* out) {
    y_tile_stats_impl<unsigned short, 6>(
        cur, cur_pitch, prev, prev_pitch, anchor, anchor_pitch,
        width, height, out);
}

// ============================================================================
// B2_gpu 通道：零拷贝 3 级金字塔稀疏 PyrLK + GPU 256 假设 RANSAC 4-DOF 相似变换
// 与 B0 共用同一趟 NVDEC 显存帧，支持 8-bit NV12 与 10-bit P010，无逐帧主机拷贝。
// ============================================================================

__device__ __forceinline__ float b2_sample_bilinear(
    const float* __restrict__ img, int w, int h, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), (float)(w - 1) - 1e-4f);
    y = fminf(fmaxf(y, 0.0f), (float)(h - 1) - 1e-4f);
    const int x0 = (int)floorf(x);
    const int y0 = (int)floorf(y);
    const int x1 = min(x0 + 1, w - 1);
    const int y1 = min(y0 + 1, h - 1);
    const float fx = x - (float)x0;
    const float fy = y - (float)y0;
    const float v00 = img[y0 * w + x0];
    const float v10 = img[y0 * w + x1];
    const float v01 = img[y1 * w + x0];
    const float v11 = img[y1 * w + x1];
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy)
         + (v01 * (1.0f - fx) + v11 * fx) * fy;
}

template <typename T, int SHIFT>
__device__ __forceinline__ void y_to_l0_f32_impl(
    const T* __restrict__ y_ptr, int y_pitch, int src_w, int src_h,
    float* __restrict__ dst_l0, int dst_w, int dst_h, float inv_scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    if (src_w == dst_w && src_h == dst_h) {
        dst_l0[y * dst_w + x] = (float)(y_ptr[(size_t)y * (size_t)y_pitch + x] >> SHIFT) * inv_scale;
        return;
    }

    const float sx0 = ((float)x * (float)src_w) / (float)dst_w;
    const float sx1 = ((float)(x + 1) * (float)src_w) / (float)dst_w;
    const float sy0 = ((float)y * (float)src_h) / (float)dst_h;
    const float sy1 = ((float)(y + 1) * (float)src_h) / (float)dst_h;
    const int ix0 = max(0, (int)floorf(sx0));
    const int ix1 = min(src_w, max(ix0 + 1, (int)ceilf(sx1)));
    const int iy0 = max(0, (int)floorf(sy0));
    const int iy1 = min(src_h, max(iy0 + 1, (int)ceilf(sy1)));

    const int step_x = max(1, (ix1 - ix0) / 4);
    const int step_y = max(1, (iy1 - iy0) / 4);
    float sum = 0.0f;
    int cnt = 0;
    for (int yy = iy0; yy < iy1; yy += step_y) {
        const T* row = y_ptr + (size_t)yy * (size_t)y_pitch;
        for (int xx = ix0; xx < ix1; xx += step_x) {
            sum += (float)(row[xx] >> SHIFT);
            cnt++;
        }
    }
    dst_l0[y * dst_w + x] = (sum / (float)max(1, cnt)) * inv_scale;
}

extern "C" __global__ void nv12_y_to_l0_f32(
    const uint8_t* __restrict__ y_ptr, int y_pitch, int src_w, int src_h,
    float* __restrict__ dst_l0, int dst_w, int dst_h) {
    y_to_l0_f32_impl<uint8_t, 0>(y_ptr, y_pitch, src_w, src_h, dst_l0, dst_w, dst_h, 1.0f);
}

// 10-bit P010（NVDEC P016 高位对齐）：>>6 转 10-bit (0..1023)，再 ×0.25 映射到 0..255.75
// 保留 2-bit 亚灰阶精度，同时与 8-bit NV12 共用后续全部金字塔/LK/RANSAC 核。
extern "C" __global__ void p010_y_to_l0_f32(
    const uint16_t* __restrict__ y_ptr, int y_pitch, int src_w, int src_h,
    float* __restrict__ dst_l0, int dst_w, int dst_h) {
    y_to_l0_f32_impl<uint16_t, 6>(y_ptr, y_pitch, src_w, src_h, dst_l0, dst_w, dst_h, 0.25f);
}

extern "C" __global__ void pyr_down_2x_f32(
    const float* __restrict__ src, int sw, int sh,
    float* __restrict__ dst, int dw, int dh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const int sx = min(x * 2, sw - 1);
    const int sy = min(y * 2, sh - 1);
    const int sx1 = min(sx + 1, sw - 1);
    const int sy1 = min(sy + 1, sh - 1);
    dst[y * dw + x] = 0.25f * (src[sy * sw + sx] + src[sy * sw + sx1]
                             + src[sy1 * sw + sx] + src[sy1 * sw + sx1]);
}

__device__ __forceinline__ void b2_reduce1_256(float s_buf[][256], int ch, int tid) {
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[ch][tid] += s_buf[ch][tid + s];
        __syncthreads();
    }
}

__device__ __forceinline__ void b2_reduce2_256(float s_buf[][256], int c0, int c1, int tid) {
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_buf[c0][tid] += s_buf[c0][tid + s];
            s_buf[c1][tid] += s_buf[c1][tid + s];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void b2_reduce3_256(float s_buf[][256], int tid) {
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_buf[0][tid] += s_buf[0][tid + s];
            s_buf[1][tid] += s_buf[1][tid + s];
            s_buf[2][tid] += s_buf[2][tid + s];
        }
        __syncthreads();
    }
}

template <bool EXT>
__device__ __forceinline__ void pyrlk_track_fb_impl(
    const float* __restrict__ p0, const float* __restrict__ c0, int w0, int h0,
    const float* __restrict__ p1, const float* __restrict__ c1, int w1, int h1,
    const float* __restrict__ p2, const float* __restrict__ c2, int w2, int h2,
    int cols, int rows, float min_grad, float max_fb,
    float* __restrict__ pts_out) {
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;
    if (pid >= cols * rows) return;

    const int stride = EXT ? 6 : 5;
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

    if (tid == 0) { s_u = 0.0f; s_v = 0.0f; s_ok = 1.0f; }
    __syncthreads();

    float gmag_local = 0.0f;
    if (active) {
        const float x = base_x + (float)ox;
        const float y = base_y + (float)oy;
        const float gx = 0.5f * (b2_sample_bilinear(p0, w0, h0, x + 1.0f, y)
                               - b2_sample_bilinear(p0, w0, h0, x - 1.0f, y));
        const float gy = 0.5f * (b2_sample_bilinear(p0, w0, h0, x, y + 1.0f)
                               - b2_sample_bilinear(p0, w0, h0, x, y - 1.0f));
        gmag_local = sqrtf(gx * gx + gy * gy);
    }
    s_buf[0][tid] = gmag_local;
    b2_reduce1_256(s_buf, 0, tid);
    if (tid == 0 && (s_buf[0][0] / 225.0f) < min_grad) {
        s_ok = 0.0f;
        pts_out[pid * stride + 0] = base_x;
        pts_out[pid * stride + 1] = base_y;
        pts_out[pid * stride + 2] = base_x;
        pts_out[pid * stride + 3] = base_y;
        pts_out[pid * stride + 4] = 0.0f;
        if (EXT) pts_out[pid * stride + 5] = 0.0f;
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
            const float x = lx + (float)ox;
            const float y = ly + (float)oy;
            tval = b2_sample_bilinear(P, W, H, x, y);
            ix = 0.5f * (b2_sample_bilinear(P, W, H, x + 1.0f, y)
                       - b2_sample_bilinear(P, W, H, x - 1.0f, y));
            iy = 0.5f * (b2_sample_bilinear(P, W, H, x, y + 1.0f)
                       - b2_sample_bilinear(P, W, H, x, y - 1.0f));
        }
        s_buf[0][tid] = ix * ix;
        s_buf[1][tid] = ix * iy;
        s_buf[2][tid] = iy * iy;
        b2_reduce3_256(s_buf, tid);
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
                const float x = lx + (float)ox + s_u;
                const float y = ly + (float)oy + s_v;
                const float err = b2_sample_bilinear(C, W, H, x, y) - tval;
                bx = ix * err;
                by = iy * err;
            }
            s_buf[3][tid] = bx;
            s_buf[4][tid] = by;
            b2_reduce2_256(s_buf, 3, 4, tid);
            if (tid == 0) {
                const float sum_bx = -s_buf[3][0];
                const float sum_by = -s_buf[4][0];
                const float du = ( s_gyy * sum_bx - s_gxy * sum_by) / s_det;
                const float dv = (-s_gxy * sum_bx + s_gxx * sum_by) / s_det;
                s_u += fminf(fmaxf(du, -8.0f), 8.0f);
                s_v += fminf(fmaxf(dv, -8.0f), 8.0f);
            }
            __syncthreads();
        }
    }

    const float qx = base_x + s_u;
    const float qy = base_y + s_v;
    if (qx < 8.0f || qx > (float)(w0 - 9) || qy < 8.0f || qy > (float)(h0 - 9)) {
        if (tid == 0) {
            pts_out[pid * stride + 0] = base_x;
            pts_out[pid * stride + 1] = base_y;
            pts_out[pid * stride + 2] = qx;
            pts_out[pid * stride + 3] = qy;
            pts_out[pid * stride + 4] = 0.0f;
            if (EXT) pts_out[pid * stride + 5] = 10.0f;
        }
        return;
    }

    __shared__ float s_ub, s_vb;
    if (tid == 0) { s_ub = -s_u; s_vb = -s_v; }
    __syncthreads();

    float cval = 0.0f, cix = 0.0f, ciy = 0.0f;
    if (active) {
        const float x = qx + (float)ox;
        const float y = qy + (float)oy;
        cval = b2_sample_bilinear(c0, w0, h0, x, y);
        cix = 0.5f * (b2_sample_bilinear(c0, w0, h0, x + 1.0f, y)
                    - b2_sample_bilinear(c0, w0, h0, x - 1.0f, y));
        ciy = 0.5f * (b2_sample_bilinear(c0, w0, h0, x, y + 1.0f)
                    - b2_sample_bilinear(c0, w0, h0, x, y - 1.0f));
    }
    s_buf[0][tid] = cix * cix;
    s_buf[1][tid] = cix * ciy;
    s_buf[2][tid] = ciy * ciy;
    b2_reduce3_256(s_buf, tid);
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
                const float x = qx + (float)ox + s_ub;
                const float y = qy + (float)oy + s_vb;
                const float err = b2_sample_bilinear(p0, w0, h0, x, y) - cval;
                bx = cix * err;
                by = ciy * err;
            }
            s_buf[3][tid] = bx;
            s_buf[4][tid] = by;
            b2_reduce2_256(s_buf, 3, 4, tid);
            if (tid == 0) {
                const float sum_bx = -s_buf[3][0];
                const float sum_by = -s_buf[4][0];
                const float du = ( s_gyy * sum_bx - s_gxy * sum_by) / s_det;
                const float dv = (-s_gxy * sum_bx + s_gxx * sum_by) / s_det;
                s_ub += fminf(fmaxf(du, -6.0f), 6.0f);
                s_vb += fminf(fmaxf(dv, -6.0f), 6.0f);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const float fb = hypotf(s_u + s_ub, s_v + s_vb);
        pts_out[pid * stride + 0] = base_x;
        pts_out[pid * stride + 1] = base_y;
        pts_out[pid * stride + 2] = qx;
        pts_out[pid * stride + 3] = qy;
        if (EXT) {
            pts_out[pid * stride + 4] = (s_det >= 1e-2f && isfinite(fb)) ? 1.0f : 0.0f;
            pts_out[pid * stride + 5] = fminf(fb, max_fb);
        } else {
            pts_out[pid * stride + 4] = (s_det >= 1e-2f && fb < max_fb) ? 1.0f : 0.0f;
        }
    }
}

// 3 级稀疏金字塔 IC-LK + 纹理筛选 + 反向光流一致性校验（每点 1 个 256 线程 block）
// pts_out[pid * 5 + {0:px, 1:py, 2:qx, 3:qy, 4:ok}]
extern "C" __global__ void pyrlk_track_fb(
    const float* __restrict__ p0, const float* __restrict__ c0, int w0, int h0,
    const float* __restrict__ p1, const float* __restrict__ c1, int w1, int h1,
    const float* __restrict__ p2, const float* __restrict__ c2, int w2, int h2,
    int cols, int rows, float min_grad, float max_fb,
    float* __restrict__ pts_out) {
    pyrlk_track_fb_impl<false>(p0, c0, w0, h0, p1, c1, w1, h1, p2, c2, w2, h2,
                               cols, rows, min_grad, max_fb, pts_out);
}

// 单 block 256 假设 GPU RANSAC 4-DOF 相似变换拟合 + 内点闭式最小二乘精修 + B2 截尾残差 + 原始位移 p98
// model_out[0..8]: {a, b, tx, ty, cam_mag_1080p, b2_score, n_valid, n_inliers, flow_p98_pct}
// 注意：有效追踪点 nv < 12 时输出 b2_score = -1.0f, flow_p98_pct = -1.0f（明确标记失效，绝不写 0.0 误判重复帧）
extern "C" __global__ void ransac_similarity_and_b2(
    const float* __restrict__ pts_in, int n_pts,
    int w0, int h0, float scale_to_1080p, float inlier_thr,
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

    const int nv = s_valid;
    if (nv < 12) {
        if (tid == 0) {
            model_out[0] = 1.0f; model_out[1] = 0.0f;
            model_out[2] = 0.0f; model_out[3] = 0.0f;
            model_out[4] = 0.0f; model_out[5] = -1.0f;
            model_out[6] = (float)nv; model_out[7] = 0.0f;
            model_out[8] = -1.0f;
        }
        return;
    }

    const uint32_t h1 = ((uint32_t)(tid + 1) * 2654435761u) ^ 0x9e3779b9u;
    const uint32_t h2 = ((uint32_t)(tid + 257) * 2246822519u) ^ 0x85ebca6bu;
    const int i0 = (int)(h1 % (uint32_t)nv);
    int i1 = (int)(h2 % (uint32_t)nv);
    if (i1 == i0) i1 = (i0 + nv / 2) % nv;

    const float dpx = spx[i1] - spx[i0];
    const float dpy = spy[i1] - spy[i0];
    const float denom = dpx * dpx + dpy * dpy;
    int cnt = 0;
    float esum = 1e9f;
    float a = 1.0f, b = 0.0f, tx = 0.0f, ty = 0.0f;

    if (denom > 100.0f) {
        const float dqx = sqx[i1] - sqx[i0];
        const float dqy = sqy[i1] - sqy[i0];
        a = (dpx * dqx + dpy * dqy) / denom;
        b = (dpx * dqy - dpy * dqx) / denom;
        const float sc = hypotf(a, b);
        if (sc > 0.85f && sc < 1.18f) {
            tx = sqx[i0] - (a * spx[i0] - b * spy[i0]);
            ty = sqy[i0] - (b * spx[i0] + a * spy[i0]);
            esum = 0.0f;
            for (int k = 0; k < nv; ++k) {
                const float ex = (a * spx[k] - b * spy[k] + tx) - sqx[k];
                const float ey = (b * spx[k] + a * spy[k] + ty) - sqy[k];
                const float e = hypotf(ex, ey);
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
            float mp_x = 0.0f, mp_y = 0.0f, mq_x = 0.0f, mq_y = 0.0f;
            int ninl = 0;
            for (int k = 0; k < nv; ++k) {
                const float ex = (ba * spx[k] - bb * spy[k] + btx) - sqx[k];
                const float ey = (bb * spx[k] + ba * spy[k] + bty) - sqy[k];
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
                    const float ex = (ba * spx[k] - bb * spy[k] + btx) - sqx[k];
                    const float ey = (bb * spx[k] + ba * spy[k] + bty) - sqy[k];
                    if (hypotf(ex, ey) < inlier_thr * 1.25f) {
                        const float rx = spx[k] - mp_x;
                        const float ry = spy[k] - mp_y;
                        const float ux = sqx[k] - mq_x;
                        const float uy = sqy[k] - mq_y;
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

        const float csx[4] = {0.0f, (float)w0, 0.0f, (float)w0};
        const float csy[4] = {0.0f, 0.0f, (float)h0, (float)h0};
        float cdisp = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const float dx = (ba * csx[c] - bb * csy[c] + btx) - csx[c];
            const float dy = (bb * csx[c] + ba * csy[c] + bty) - csy[c];
            cdisp += hypotf(dx, dy);
        }
        const float cam_mag = 0.25f * cdisp * scale_to_1080p;

        float* res = spx;
        float* disp = spy;
        const float inv_short = 1.0f / (float)max(1, min(w0, h0));
        for (int k = 0; k < nv; ++k) {
            const float px = spx[k], py = spy[k];
            const float qx = sqx[k], qy = sqy[k];
            const float ex = (ba * px - bb * py + btx) - qx;
            const float ey = (bb * px + ba * py + bty) - qy;
            res[k] = hypotf(ex, ey) * scale_to_1080p;
            disp[k] = hypotf(qx - px, qy - py) * inv_short;
        }
        for (int gap = nv >> 1; gap > 0; gap >>= 1) {
            for (int i = gap; i < nv; ++i) {
                const float tmp = res[i];
                int j = i;
                while (j >= gap && res[j - gap] > tmp) {
                    res[j] = res[j - gap];
                    j -= gap;
                }
                res[j] = tmp;
            }
        }
        for (int gap = nv >> 1; gap > 0; gap >>= 1) {
            for (int i = gap; i < nv; ++i) {
                const float tmp = disp[i];
                int j = i;
                while (j >= gap && disp[j - gap] > tmp) {
                    disp[j] = disp[j - gap];
                    j -= gap;
                }
                disp[j] = tmp;
            }
        }
        const int i85 = min(nv - 1, (int)(0.85f * (float)(nv - 1)));
        const int i92 = min(nv - 1, (int)(0.92f * (float)(nv - 1)));
        const int i98 = min(nv - 1, (int)(0.98f * (float)(nv - 1)));
        const float p85 = res[i85];
        const float p92 = res[i92];
        float tsum = 0.0f;
        for (int k = 0; k <= i92; ++k) tsum += res[k];
        const float tmean = tsum / (float)(i92 + 1);
        const float b2_score = 0.45f * p85 + 0.35f * p92 + 0.20f * tmean;
        const float flow_p98 = disp[i98];

        model_out[0] = ba;
        model_out[1] = bb;
        model_out[2] = btx;
        model_out[3] = bty;
        model_out[4] = cam_mag;
        model_out[5] = b2_score;
        model_out[6] = (float)nv;
        model_out[7] = (float)binl;
        model_out[8] = flow_p98;
    }
}

// ============================================================================
// GIMM-VFI-R-P 零 PyTorch 模块化 TensorRT 配套 CUDA 核
// 1. softsplat_linear_accum_f32 / softsplat_zeroeps_norm_f32（linear-zeroeps 前向 splat）
// 2. bilinear_resize_rgb_f32（全分辨率 NCHW RGB -> 锚定内部工作分辨率，align_corners=False）
// ============================================================================

extern "C" __global__ void softsplat_linear_accum_f32(
    const float* __restrict__ tenIn,
    const float* __restrict__ tenFlow,
    const float* __restrict__ tenMetric,
    float* __restrict__ outAccum,
    const int C,
    const int H,
    const int W,
    const float t_scale
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = H * W;
    if (idx >= HW) return;

    const int y = idx / W;
    const int x = idx % W;

    const float fx = (float)x + tenFlow[idx] * t_scale;
    const float fy = (float)y + tenFlow[HW + idx] * t_scale;
    if (!isfinite(fx) || !isfinite(fy)) return;

    const float m = tenMetric[idx];
    if (!isfinite(m) || m == 0.0f) return;

    const int x0 = (int)floorf(fx);
    const int y0 = (int)floorf(fy);
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;

    const float dx = fx - (float)x0;
    const float dy = fy - (float)y0;
    const float w00 = (1.0f - dx) * (1.0f - dy);
    const float w10 = dx * (1.0f - dy);
    const float w01 = (1.0f - dx) * dy;
    const float w11 = dx * dy;

    const bool v00 = (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H);
    const bool v10 = (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H);
    const bool v01 = (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H);
    const bool v11 = (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H);

    const int o00 = y0 * W + x0;
    const int o10 = y0 * W + x1;
    const int o01 = y1 * W + x0;
    const int o11 = y1 * W + x1;

    float* norm_plane = outAccum + C * HW;
    if (v00) atomicAdd(&norm_plane[o00], m * w00);
    if (v10) atomicAdd(&norm_plane[o10], m * w10);
    if (v01) atomicAdd(&norm_plane[o01], m * w01);
    if (v11) atomicAdd(&norm_plane[o11], m * w11);

    for (int c = 0; c < C; ++c) {
        const float v = tenIn[c * HW + idx] * m;
        float* dst = outAccum + c * HW;
        if (v00) atomicAdd(&dst[o00], v * w00);
        if (v10) atomicAdd(&dst[o10], v * w10);
        if (v01) atomicAdd(&dst[o01], v * w01);
        if (v11) atomicAdd(&dst[o11], v * w11);
    }
}

extern "C" __global__ void softsplat_zeroeps_norm_f32(
    const float* __restrict__ accum,
    float* __restrict__ out,
    const int C,
    const int HW
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HW) return;
    float denom = accum[C * HW + idx];
    if (denom == 0.0f) denom = 1.0f;
    const float inv = 1.0f / denom;
    for (int c = 0; c < C; ++c) {
        out[c * HW + idx] = accum[c * HW + idx] * inv;
    }
}

extern "C" __global__ void bilinear_resize_rgb_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int H_in,
    const int W_in,
    const int H_out,
    const int W_out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (H_in <= 0 || W_in <= 0 || H_out <= 0 || W_out <= 0) return;
    const int HW_out = H_out * W_out;
    if (idx >= HW_out) return;
    const int oy = idx / W_out;
    const int ox = idx % W_out;

    float sy = ((float)oy + 0.5f) * ((float)H_in / (float)H_out) - 0.5f;
    float sx = ((float)ox + 0.5f) * ((float)W_in / (float)W_out) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), (float)(H_in - 1));
    sx = fminf(fmaxf(sx, 0.0f), (float)(W_in - 1));

    const int y0 = (int)floorf(sy);
    const int x0 = (int)floorf(sx);
    const int y1 = min(y0 + 1, H_in - 1);
    const int x1 = min(x0 + 1, W_in - 1);
    const float wy = sy - (float)y0;
    const float wx = sx - (float)x0;

    const int HW_in = H_in * W_in;
    for (int c = 0; c < 3; ++c) {
        const float* p = src + c * HW_in;
        const float v00 = p[y0 * W_in + x0];
        const float v10 = p[y0 * W_in + x1];
        const float v01 = p[y1 * W_in + x0];
        const float v11 = p[y1 * W_in + x1];
        const float top = v00 + (v10 - v00) * wx;
        const float bot = v01 + (v11 - v01) * wx;
        dst[c * HW_out + idx] = top + (bot - top) * wy;
    }
}

// 3. gimm_fused_warp_{f16,f32}: 零中间张量融合 4×Resize + 2×GridSample(border) + 混合
//    消除 GimmCombineDyn 中 ~750 MB/帧 的 4K 中间张量物化，原生支持任意 (H, W) × (H_ds, W_ds)
__device__ __forceinline__ float _gimm_sample_ds(
    const float* __restrict__ plane, int o00, int o10, int o01, int o11,
    float b00, float b10, float b01, float b11) {
    return b00 * plane[o00] + b10 * plane[o10] + b01 * plane[o01] + b11 * plane[o11];
}

__device__ __forceinline__ void _gimm_sample_rgb_border(
    const float* __restrict__ im, int H, int W, int HW,
    float px, float py, float& r, float& g, float& b) {
    px = fminf(fmaxf(px, 0.0f), (float)(W - 1));
    py = fminf(fmaxf(py, 0.0f), (float)(H - 1));
    const int x0 = (int)floorf(px);
    const int y0 = (int)floorf(py);
    const int x1 = min(x0 + 1, W - 1);
    const int y1 = min(y0 + 1, H - 1);
    const float wx = px - (float)x0;
    const float wy = py - (float)y0;
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w10 = (1.0f - wy) * wx;
    const float w01 = wy * (1.0f - wx);
    const float w11 = wy * wx;
    const int o00 = y0 * W + x0;
    const int o10 = y0 * W + x1;
    const int o01 = y1 * W + x0;
    const int o11 = y1 * W + x1;
    const float* p0 = im;
    const float* p1 = im + HW;
    const float* p2 = im + 2 * HW;
    r = 2.0f * (w00 * p0[o00] + w10 * p0[o10] + w01 * p0[o01] + w11 * p0[o11]) - 1.0f;
    g = 2.0f * (w00 * p1[o00] + w10 * p1[o10] + w01 * p1[o01] + w11 * p1[o11]) - 1.0f;
    b = 2.0f * (w00 * p2[o00] + w10 * p2[o10] + w01 * p2[o01] + w11 * p2[o11]) - 1.0f;
}

template <typename OutT>
__device__ __forceinline__ OutT _gimm_cast_out(float v);
template <> __device__ __forceinline__ float _gimm_cast_out<float>(float v) { return v; }
template <> __device__ __forceinline__ uint16_t _gimm_cast_out<uint16_t>(float v) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

template <typename OutT>
__device__ __forceinline__ void gimm_fused_warp_impl(
    const float* __restrict__ im0_full,
    const float* __restrict__ im1_full,
    const float* __restrict__ flow0_3,
    const float* __restrict__ flow1_3,
    const float* __restrict__ mask_3,
    const float* __restrict__ img_res,
    OutT* __restrict__ warps_out,
    const int H, const int W,
    const int H_ds, const int W_ds) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H || H_ds <= 0 || W_ds <= 0) return;

    const float scale_x = (float)W / (float)W_ds;
    const float scale_y = (float)H / (float)H_ds;
    float sx = ((float)x + 0.5f) * ((float)W_ds / (float)W) - 0.5f;
    float sy = ((float)y + 0.5f) * ((float)H_ds / (float)H) - 0.5f;
    sx = fminf(fmaxf(sx, 0.0f), (float)(W_ds - 1));
    sy = fminf(fmaxf(sy, 0.0f), (float)(H_ds - 1));
    const int x0 = (int)floorf(sx);
    const int y0 = (int)floorf(sy);
    const int x1 = min(x0 + 1, W_ds - 1);
    const int y1 = min(y0 + 1, H_ds - 1);
    const float wx = sx - (float)x0;
    const float wy = sy - (float)y0;
    const float b00 = (1.0f - wy) * (1.0f - wx);
    const float b10 = (1.0f - wy) * wx;
    const float b01 = wy * (1.0f - wx);
    const float b11 = wy * wx;
    const int o00 = y0 * W_ds + x0;
    const int o10 = y0 * W_ds + x1;
    const int o01 = y1 * W_ds + x0;
    const int o11 = y1 * W_ds + x1;
    const int HW_ds = H_ds * W_ds;
    const int HW = H * W;
    const int idx = y * W + x;

    #pragma unroll
    for (int br = 0; br < 3; ++br) {
        const float f0x = _gimm_sample_ds(flow0_3 + (br * 2 + 0) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);
        const float f0y = _gimm_sample_ds(flow0_3 + (br * 2 + 1) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);
        const float f1x = _gimm_sample_ds(flow1_3 + (br * 2 + 0) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);
        const float f1y = _gimm_sample_ds(flow1_3 + (br * 2 + 1) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);
        const float m   = _gimm_sample_ds(mask_3  + br * HW_ds,           o00, o10, o01, o11, b00, b10, b01, b11);
        const float r0  = _gimm_sample_ds(img_res + (br * 3 + 0) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);
        const float r1  = _gimm_sample_ds(img_res + (br * 3 + 1) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);
        const float r2  = _gimm_sample_ds(img_res + (br * 3 + 2) * HW_ds, o00, o10, o01, o11, b00, b10, b01, b11);

        float i0r, i0g, i0b, i1r, i1g, i1b;
        _gimm_sample_rgb_border(im0_full, H, W, HW, (float)x + f0x * scale_x, (float)y + f0y * scale_y, i0r, i0g, i0b);
        _gimm_sample_rgb_border(im1_full, H, W, HW, (float)x + f1x * scale_x, (float)y + f1y * scale_y, i1r, i1g, i1b);

        const float om = 1.0f - m;
        warps_out[(br * 3 + 0) * HW + idx] = _gimm_cast_out<OutT>(m * i0r + om * i1r + r0);
        warps_out[(br * 3 + 1) * HW + idx] = _gimm_cast_out<OutT>(m * i0g + om * i1g + r1);
        warps_out[(br * 3 + 2) * HW + idx] = _gimm_cast_out<OutT>(m * i0b + om * i1b + r2);
    }
}

extern "C" __global__ void gimm_fused_warp_f32(
    const float* __restrict__ im0_full, const float* __restrict__ im1_full,
    const float* __restrict__ flow0_3, const float* __restrict__ flow1_3,
    const float* __restrict__ mask_3, const float* __restrict__ img_res,
    float* __restrict__ warps_out, int H, int W, int H_ds, int W_ds) {
    gimm_fused_warp_impl<float>(im0_full, im1_full, flow0_3, flow1_3, mask_3, img_res,
                                warps_out, H, W, H_ds, W_ds);
}

extern "C" __global__ void gimm_fused_warp_f16(
    const float* __restrict__ im0_full, const float* __restrict__ im1_full,
    const float* __restrict__ flow0_3, const float* __restrict__ flow1_3,
    const float* __restrict__ mask_3, const float* __restrict__ img_res,
    uint16_t* __restrict__ warps_out, int H, int W, int H_ds, int W_ds) {
    gimm_fused_warp_impl<uint16_t>(im0_full, im1_full, flow0_3, flow1_3, mask_3, img_res,
                                   warps_out, H, W, H_ds, W_ds);
}

__device__ __forceinline__ uint16_t f32_to_f16_ptx(float v) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float f16_to_f32_ptx(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// 4. chw_to_hwc_f16 & pyr_avgpool2x_hwc_f16: 为 O(N) 局部相关提供 128-bit uint4 连续访存 FP16 金字塔
extern "C" __global__ void chw_to_hwc_f16(
    const float* __restrict__ src, uint16_t* __restrict__ dst,
    int C, int H, int W) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || y >= H || c >= C) return;
    const int HW = H * W;
    dst[((size_t)y * W + x) * C + c] = f32_to_f16_ptx(src[(size_t)c * HW + y * W + x]);
}

extern "C" __global__ void pyr_avgpool2x_hwc_f16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int C, int H, int W) {
    const int dw = W >> 1;
    const int dh = H >> 1;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int ox = blockIdx.y;
    const int oy = blockIdx.z;
    if (c >= C || ox >= dw || oy >= dh) return;
    const int sy = oy << 1;
    const int sx = ox << 1;
    const float a = f16_to_f32_ptx(src[((size_t)sy * W + sx) * C + c]);
    const float b = f16_to_f32_ptx(src[((size_t)sy * W + sx + 1) * C + c]);
    const float e = f16_to_f32_ptx(src[((size_t)(sy + 1) * W + sx) * C + c]);
    const float d = f16_to_f32_ptx(src[((size_t)(sy + 1) * W + sx + 1) * C + c]);
    dst[((size_t)oy * dw + ox) * C + c] = f32_to_f16_ptx(0.25f * (a + b + e + d));
}

// 5. corr_lookup_4lvl_f16: 严格等价于 GridSample(AvgPool2d^l(f0^T @ f1), q + delta) 的 O(N) 按需局部相关核
//    HWC FP16 + 128-bit uint4 (8 half/lane, C=256 恰好 32 lane 一次加载完，零内层循环，FP32 累加)
//    支持单次发射 1 方向 (grid.z=1) 或双向 (grid.z=2: dir0=f0->f1, dir1=f1->f0)
//    Grid: (wd, ht, n_dirs), Block: (256,) (8 warps)
extern "C" __global__ void corr_lookup_4lvl_f16(
    const uint16_t* __restrict__ f0_l0,
    const uint16_t* __restrict__ f0_l1,
    const uint16_t* __restrict__ f0_l2,
    const uint16_t* __restrict__ f0_l3,
    const uint16_t* __restrict__ f1_l0,
    const uint16_t* __restrict__ f1_l1,
    const uint16_t* __restrict__ f1_l2,
    const uint16_t* __restrict__ f1_l3,
    const float* __restrict__ flow0,      // [2, ht, wd] for dir 0 (f0 -> f1)
    const float* __restrict__ flow1,      // [2, ht, wd] for dir 1 (f1 -> f0), nullable if grid.z==1
    float* __restrict__ out_corr0,        // [324, ht, wd]
    float* __restrict__ out_corr1,        // [324, ht, wd], nullable if grid.z==1
    int C, int ht, int wd,
    float flow_scale0,
    float flow_scale1,
    float dot_scale)
{
    const int x = blockIdx.x;
    const int y = blockIdx.y;
    const int dir = blockIdx.z;
    const int tid = threadIdx.x;
    if (x >= wd || y >= ht) return;
    const int HW = ht * wd;
    const int p_idx = y * wd + x;
    const int C8 = C >> 3;  // 32 for C=256

    const uint16_t* q_base = (dir == 0) ? f0_l0 : f1_l0;
    const uint16_t* pyr[4] = {
        (dir == 0) ? f1_l0 : f0_l0,
        (dir == 0) ? f1_l1 : f0_l1,
        (dir == 0) ? f1_l2 : f0_l2,
        (dir == 0) ? f1_l3 : f0_l3,
    };
    const float* fl = (dir == 0) ? flow0 : flow1;
    const float fs = (dir == 0) ? flow_scale0 : flow_scale1;
    float* out_corr = (dir == 0) ? out_corr0 : out_corr1;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Each lane keeps its 8 query channels in registers (no shared mem needed for f0!)
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f, q4 = 0.f, q5 = 0.f, q6 = 0.f, q7 = 0.f;
    if (lane < C8) {
        const uint4 vq = (reinterpret_cast<const uint4*>(q_base) + (size_t)p_idx * C8)[lane];
        q0 = f16_to_f32_ptx((uint16_t)(vq.x & 0xffffu));
        q1 = f16_to_f32_ptx((uint16_t)(vq.x >> 16));
        q2 = f16_to_f32_ptx((uint16_t)(vq.y & 0xffffu));
        q3 = f16_to_f32_ptx((uint16_t)(vq.y >> 16));
        q4 = f16_to_f32_ptx((uint16_t)(vq.z & 0xffffu));
        q5 = f16_to_f32_ptx((uint16_t)(vq.z >> 16));
        q6 = f16_to_f32_ptx((uint16_t)(vq.w & 0xffffu));
        q7 = f16_to_f32_ptx((uint16_t)(vq.w >> 16));
    }

    __shared__ float s_dot[100];
    const float cx = (float)x + fl[p_idx] * fs;
    const float cy = (float)y + fl[HW + p_idx] * fs;

    int wls[4] = {wd, wd >> 1, wd >> 2, wd >> 3};
    int hls[4] = {ht, ht >> 1, ht >> 2, ht >> 3};

    for (int lvl = 0; lvl < 4; ++lvl) {
        const float inv_s = 1.0f / (float)(1 << lvl);
        const float qx = cx * inv_s;
        const float qy = cy * inv_s;
        const int ix0 = (int)floorf(qx) - 4;
        const int iy0 = (int)floorf(qy) - 4;
        const float wx = qx - floorf(qx);
        const float wy = qy - floorf(qy);
        const int wl = wls[lvl];
        const int hl = hls[lvl];
        const uint4* f1_8 = reinterpret_cast<const uint4*>(pyr[lvl]);

        for (int idx100 = warp_id; idx100 < 100; idx100 += 8) {
            const int a = idx100 / 10;
            const int b = idx100 % 10;
            const int sy = iy0 + a;
            const int sx = ix0 + b;
            float acc = 0.0f;
            if (sx >= 0 && sx < wl && sy >= 0 && sy < hl) {
                if (lane < C8) {
                    const uint4 vk = (f1_8 + ((size_t)sy * wl + sx) * C8)[lane];
                    acc += q0 * f16_to_f32_ptx((uint16_t)(vk.x & 0xffffu));
                    acc += q1 * f16_to_f32_ptx((uint16_t)(vk.x >> 16));
                    acc += q2 * f16_to_f32_ptx((uint16_t)(vk.y & 0xffffu));
                    acc += q3 * f16_to_f32_ptx((uint16_t)(vk.y >> 16));
                    acc += q4 * f16_to_f32_ptx((uint16_t)(vk.z & 0xffffu));
                    acc += q5 * f16_to_f32_ptx((uint16_t)(vk.z >> 16));
                    acc += q6 * f16_to_f32_ptx((uint16_t)(vk.w & 0xffffu));
                    acc += q7 * f16_to_f32_ptx((uint16_t)(vk.w >> 16));
                }
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_down_sync(0xffffffff, acc, off);
                }
                acc *= dot_scale;
            }
            if (lane == 0) s_dot[idx100] = acc;
        }
        __syncthreads();

        if (tid < 81) {
            // Match GIMM/RAFT torch.meshgrid(dy, dx, indexing="ij") -> delta[...,0]=dy (x-axis), delta[...,1]=dx (y-axis)
            const int ix = tid / 9;
            const int iy = tid % 9;
            const float v00 = s_dot[iy * 10 + ix];
            const float v10 = s_dot[iy * 10 + ix + 1];
            const float v01 = s_dot[(iy + 1) * 10 + ix];
            const float v11 = s_dot[(iy + 1) * 10 + ix + 1];
            const float w00 = (1.0f - wy) * (1.0f - wx);
            const float w10 = (1.0f - wy) * wx;
            const float w01 = wy * (1.0f - wx);
            const float w11 = wy * wx;
            out_corr[(size_t)(lvl * 81 + tid) * HW + p_idx] =
                w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
        }
        __syncthreads();
    }
}

// =========================================================================
// UI Protect (60fps HUD / Text Passthrough on Dropped Source Frames)
// =========================================================================
// 1) Compute binary UI change mask from planar RGB float32 [0,1] (prev vs dropped):
//    - If n_boxes > 0 (ROI-gated mode), only pixels inside at least one box [x0,y0,x1,y1]
//      are evaluated; pixels outside boxes are forced to 0.
//    - If n_boxes == 0 (full-frame auto diff mode), all pixels are evaluated.
//    - Pixels with max(|dR|,|dG|,|dB|)*255 >= diff_thr are marked 1.0f.
extern "C" __global__ void ui_diff_mask_f32(
    const float* __restrict__ prev_rgb,
    const float* __restrict__ drop_rgb,
    float* __restrict__ mask_out,
    int w, int h, int stride_plane,
    float diff_thr,
    const float* __restrict__ boxes_px,
    int n_boxes)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    if (n_boxes > 0) {
        bool inside = false;
        const float fx = (float)x;
        const float fy = (float)y;
        for (int b = 0; b < n_boxes; ++b) {
            const float x0 = boxes_px[b * 4 + 0];
            const float y0 = boxes_px[b * 4 + 1];
            const float x1 = boxes_px[b * 4 + 2];
            const float y1 = boxes_px[b * 4 + 3];
            if (fx >= x0 && fx <= x1 && fy >= y0 && fy <= y1) {
                inside = true;
                break;
            }
        }
        if (!inside) {
            mask_out[idx] = 0.0f;
            return;
        }
    }

    const float dr = fabsf(drop_rgb[idx] - prev_rgb[idx]);
    const float dg = fabsf(drop_rgb[stride_plane + idx] - prev_rgb[stride_plane + idx]);
    const float db = fabsf(drop_rgb[2 * stride_plane + idx] - prev_rgb[2 * stride_plane + idx]);
    const float dmax = fmaxf(dr, fmaxf(dg, db)) * 255.0f;
    mask_out[idx] = (dmax >= diff_thr) ? 1.0f : 0.0f;
}

// 2) Soft-dilated blend of dropped source UI pixels onto interpolated planar RGB [3, H, W]:
//    Uses distance-weighted max over radius r (default 3px) so UI glyphs stay sharp
//    inside and feather smoothly over 2px at boundaries.
extern "C" __global__ void ui_dilate_blend_rgb_f32(
    const float* __restrict__ mask_in,
    const float* __restrict__ drop_rgb,
    float* __restrict__ out_rgb,
    int w, int h, int stride_plane,
    int radius)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    float alpha = mask_in[idx];
    if (alpha < 1.0f && radius > 0) {
        const int r = min(radius, 6);
        const float rf = (float)r + 0.5f;
        int y0 = max(0, y - r);
        int y1 = min(h - 1, y + r);
        int x0 = max(0, x - r);
        int x1 = min(w - 1, x + r);
        for (int yy = y0; yy <= y1; ++yy) {
            const float dy = (float)(yy - y);
            const int row = yy * w;
            for (int xx = x0; xx <= x1; ++xx) {
                if (mask_in[row + xx] > 0.5f) {
                    const float dx = (float)(xx - x);
                    const float dist = hypotf(dx, dy);
                    if (dist <= rf) {
                        // Core (<= 1.5px) stays 1.0; outer ring feathers linearly to 0
                        float a = (dist <= 1.5f) ? 1.0f : fmaxf(0.0f, 1.0f - (dist - 1.5f) / fmaxf(1.0f, rf - 1.5f));
                        if (a > alpha) alpha = a;
                    }
                }
            }
        }
    }
    if (alpha <= 0.001f) return;

    const float inv = 1.0f - alpha;
    out_rgb[idx] = alpha * drop_rgb[idx] + inv * out_rgb[idx];
    out_rgb[stride_plane + idx] = alpha * drop_rgb[stride_plane + idx] + inv * out_rgb[stride_plane + idx];
    out_rgb[2 * stride_plane + idx] = alpha * drop_rgb[2 * stride_plane + idx] + inv * out_rgb[2 * stride_plane + idx];
}

// =========================================================================
// Split Dynamic FP16 RIFE Kernels (4.17_lite / 4.22_lite / 4.26_heavy)
// Supports arbitrary c_enc (4/16), c_feat (0/8), continuous scale (0, 1],
// and optional per-pixel DRBA t_map (zero overhead when t_map == nullptr).
// =========================================================================

struct _RifeBilinTap {
    int o00, o10, o01, o11;
    float w00, w10, w01, w11;
};

__device__ __forceinline__ _RifeBilinTap _rife_make_tap(int H, int W, float px, float py) {
    px = fminf(fmaxf(px, 0.0f), (float)(W - 1));
    py = fminf(fmaxf(py, 0.0f), (float)(H - 1));
    const int x0 = (int)floorf(px);
    const int y0 = (int)floorf(py);
    const int x1 = min(x0 + 1, W - 1);
    const int y1 = min(y0 + 1, H - 1);
    const float wx = px - (float)x0;
    const float wy = py - (float)y0;
    _RifeBilinTap t;
    t.o00 = y0 * W + x0;
    t.o10 = y0 * W + x1;
    t.o01 = y1 * W + x0;
    t.o11 = y1 * W + x1;
    t.w00 = (1.0f - wy) * (1.0f - wx);
    t.w10 = (1.0f - wy) * wx;
    t.w01 = wy * (1.0f - wx);
    t.w11 = wy * wx;
    return t;
}

__device__ __forceinline__ float _rife_fetch_f16(const uint16_t* __restrict__ plane, const _RifeBilinTap& t) {
    return t.w00 * f16_to_f32_ptx(plane[t.o00])
         + t.w10 * f16_to_f32_ptx(plane[t.o10])
         + t.w01 * f16_to_f32_ptx(plane[t.o01])
         + t.w11 * f16_to_f32_ptx(plane[t.o11]);
}

__device__ __forceinline__ float _rife_fetch_f32(const float* __restrict__ plane, const _RifeBilinTap& t) {
    return t.w00 * plane[t.o00]
         + t.w10 * plane[t.o10]
         + t.w01 * plane[t.o01]
         + t.w11 * plane[t.o11];
}

// 1) Cast (and optionally bilinearly resize) planar FP32 RGB [3, H_in, W_in] -> FP16 RGB [3, H_out, W_out]
extern "C" __global__ void rgb_f32_resize_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int H_in, int W_in,
    int H_out, int W_out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_out || y >= H_out || H_in <= 0 || W_in <= 0) return;

    const size_t HW_in = (size_t)H_in * W_in;
    const size_t HW_out = (size_t)H_out * W_out;
    const size_t idx = (size_t)y * W_out + x;

    if (H_in == H_out && W_in == W_out) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            dst[(size_t)c * HW_out + idx] = f32_to_f16_ptx(src[(size_t)c * HW_in + idx]);
        }
        return;
    }

    const float sx = ((float)x + 0.5f) * ((float)W_in / (float)W_out) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H_in / (float)H_out) - 0.5f;
    const _RifeBilinTap tap = _rife_make_tap(H_in, W_in, sx, sy);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        dst[(size_t)c * HW_out + idx] = f32_to_f16_ptx(_rife_fetch_f32(src + (size_t)c * HW_in, tap));
    }
}

// 2) Fused downsample + pack [img0(3), img1(3), f0(c_enc), f1(c_enc), t(1)] FP16 for block0
extern "C" __global__ void rife_pack_b0_f16(
    const uint16_t* __restrict__ img0,
    const uint16_t* __restrict__ img1,
    const uint16_t* __restrict__ f0,
    const uint16_t* __restrict__ f1,
    const float* __restrict__ t_map,   // nullable: [H_t, W_t] FP32 DRBA per-pixel timestep
    uint16_t* __restrict__ out_buf,    // [6 + 2*c_enc + 1, Ho, Wo]
    int H, int W, int Ho, int Wo,
    int Ht_map, int Wt_map,
    int c_enc,
    float t_val)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;

    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const _RifeBilinTap tap = _rife_make_tap(H, W, sx, sy);
    const size_t HW = (size_t)H * W;
    const size_t HWo = (size_t)Ho * Wo;
    const size_t idx = (size_t)y * Wo + x;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(size_t)c * HWo + idx]       = f32_to_f16_ptx(_rife_fetch_f16(img0 + (size_t)c * HW, tap));
        out_buf[(size_t)(3 + c) * HWo + idx] = f32_to_f16_ptx(_rife_fetch_f16(img1 + (size_t)c * HW, tap));
    }
    for (int c = 0; c < c_enc; ++c) {
        out_buf[(size_t)(6 + c) * HWo + idx]         = f32_to_f16_ptx(_rife_fetch_f16(f0 + (size_t)c * HW, tap));
        out_buf[(size_t)(6 + c_enc + c) * HWo + idx] = f32_to_f16_ptx(_rife_fetch_f16(f1 + (size_t)c * HW, tap));
    }
    float tv = t_val;
    if (t_map != nullptr && Ht_map > 0 && Wt_map > 0) {
        const float tx = ((float)x + 0.5f) * ((float)Wt_map / (float)Wo) - 0.5f;
        const float ty = ((float)y + 0.5f) * ((float)Ht_map / (float)Ho) - 0.5f;
        tv = _rife_fetch_f32(t_map, _rife_make_tap(Ht_map, Wt_map, tx, ty));
    }
    out_buf[(size_t)(6 + 2 * c_enc) * HWo + idx] = f32_to_f16_ptx(tv);
}

// 3) Fused upsample(flow_prev + df*df_scale) + pixel-space FP16 warp of (img0,f0)/(img1,f1)
//    + pack [img0_w(3), img1_w(3), f0_w(c_enc), f1_w(c_enc), t(1), mask(1), feat(c_feat), flow_scaled(4)]
extern "C" __global__ void rife_warp_pack_f16(
    const uint16_t* __restrict__ img0,      // [3, H, W]
    const uint16_t* __restrict__ img1,      // [3, H, W]
    const uint16_t* __restrict__ f0,        // [c_enc, H, W]
    const uint16_t* __restrict__ f1,        // [c_enc, H, W]
    const uint16_t* __restrict__ flow_prev, // [4, Hb, Wb] or nullptr for block0->block1
    const uint16_t* __restrict__ b_out,     // [5 + c_feat, Hb, Wb] (df[4], mask[1], feat[c_feat])
    const float* __restrict__ t_map,        // nullable: [Ht_map, Wt_map] FP32 DRBA timestep
    uint16_t* __restrict__ out_buf,         // [12 + 2*c_enc + c_feat, Ht, Wt]
    uint16_t* __restrict__ flow_out,        // [4, Ht, Wt] or nullptr
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int Ht_map, int Wt_map,
    int c_enc, int c_feat,
    float df_scale, float flow_in_scale, float t_val)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wt || y >= Ht) return;

    const size_t HW = (size_t)H * W;
    const size_t HWb = (size_t)Hb * Wb;
    const size_t HWt = (size_t)Ht * Wt;
    const size_t idx = (size_t)y * Wt + x;

    const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
    const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
    const _RifeBilinTap btap = _rife_make_tap(Hb, Wb, bx, by);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = _rife_fetch_f16(b_out + (size_t)c * HWb, btap) * df_scale;
        if (flow_prev != nullptr) {
            v += _rife_fetch_f16(flow_prev + (size_t)c * HWb, btap);
        }
        fl[c] = v;
        if (flow_out != nullptr) {
            flow_out[(size_t)c * HWt + idx] = f32_to_f16_ptx(v);
        }
    }

    const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
    const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
    const _RifeBilinTap tap0 = _rife_make_tap(H, W, fx + fl[0], fy + fl[1]);
    const _RifeBilinTap tap1 = _rife_make_tap(H, W, fx + fl[2], fy + fl[3]);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(size_t)c * HWt + idx]       = f32_to_f16_ptx(_rife_fetch_f16(img0 + (size_t)c * HW, tap0));
        out_buf[(size_t)(3 + c) * HWt + idx] = f32_to_f16_ptx(_rife_fetch_f16(img1 + (size_t)c * HW, tap1));
    }
    for (int c = 0; c < c_enc; ++c) {
        out_buf[(size_t)(6 + c) * HWt + idx]         = f32_to_f16_ptx(_rife_fetch_f16(f0 + (size_t)c * HW, tap0));
        out_buf[(size_t)(6 + c_enc + c) * HWt + idx] = f32_to_f16_ptx(_rife_fetch_f16(f1 + (size_t)c * HW, tap1));
    }

    const int ch_t = 6 + 2 * c_enc;
    float tv = t_val;
    if (t_map != nullptr && Ht_map > 0 && Wt_map > 0) {
        if (Ht == Ht_map && Wt == Wt_map) {
            tv = t_map[idx];
        } else {
            const float tx = ((float)x + 0.5f) * ((float)Wt_map / (float)Wt) - 0.5f;
            const float ty = ((float)y + 0.5f) * ((float)Ht_map / (float)Ht) - 0.5f;
            tv = _rife_fetch_f32(t_map, _rife_make_tap(Ht_map, Wt_map, tx, ty));
        }
    }
    out_buf[(size_t)ch_t * HWt + idx] = f32_to_f16_ptx(tv);

    const int ch_mf = ch_t + 1;
    const int n_mf = 1 + c_feat;
    for (int c = 0; c < n_mf; ++c) {
        out_buf[(size_t)(ch_mf + c) * HWt + idx] = f32_to_f16_ptx(_rife_fetch_f16(b_out + (size_t)(4 + c) * HWb, btap));
    }

    const int ch_fl = ch_mf + n_mf;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        out_buf[(size_t)(ch_fl + c) * HWt + idx] = f32_to_f16_ptx(fl[c] * flow_in_scale);
    }
}

// 4) Fused final warp + sigmoid mask blend -> FP32 RGB [3, H, W]
//    Independent (flow_mul_x, flow_mul_y) = (W/Wf, H/Hf) ensures zero drift at any continuous scale!
extern "C" __global__ void rife_final_warp_blend_f16(
    const uint16_t* __restrict__ img0,      // [3, H, W]
    const uint16_t* __restrict__ img1,      // [3, H, W]
    const uint16_t* __restrict__ flow_prev, // [4, Hf, Wf]
    const uint16_t* __restrict__ b_last_out,// [5, Hf, Wf] (df[4], mask[1])
    float* __restrict__ out_rgb,            // [3, H, W] FP32
    int H, int W, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const size_t HW = (size_t)H * W;
    const size_t HWf = (size_t)Hf * Wf;
    const size_t idx = (size_t)y * W + x;

    float f0x, f0y, f1x, f1y, logit;
    if (Hf == H && Wf == W) {
        f0x = (f16_to_f32_ptx(flow_prev[0 * HW + idx]) + f16_to_f32_ptx(b_last_out[0 * HW + idx])) * flow_mul_x;
        f0y = (f16_to_f32_ptx(flow_prev[1 * HW + idx]) + f16_to_f32_ptx(b_last_out[1 * HW + idx])) * flow_mul_y;
        f1x = (f16_to_f32_ptx(flow_prev[2 * HW + idx]) + f16_to_f32_ptx(b_last_out[2 * HW + idx])) * flow_mul_x;
        f1y = (f16_to_f32_ptx(flow_prev[3 * HW + idx]) + f16_to_f32_ptx(b_last_out[3 * HW + idx])) * flow_mul_y;
        logit = f16_to_f32_ptx(b_last_out[4 * HW + idx]);
    } else {
        const float sx = ((float)x + 0.5f) * ((float)Wf / (float)W) - 0.5f;
        const float sy = ((float)y + 0.5f) * ((float)Hf / (float)H) - 0.5f;
        const _RifeBilinTap ftap = _rife_make_tap(Hf, Wf, sx, sy);
        f0x = (_rife_fetch_f16(flow_prev + 0 * HWf, ftap) + _rife_fetch_f16(b_last_out + 0 * HWf, ftap)) * flow_mul_x;
        f0y = (_rife_fetch_f16(flow_prev + 1 * HWf, ftap) + _rife_fetch_f16(b_last_out + 1 * HWf, ftap)) * flow_mul_y;
        f1x = (_rife_fetch_f16(flow_prev + 2 * HWf, ftap) + _rife_fetch_f16(b_last_out + 2 * HWf, ftap)) * flow_mul_x;
        f1y = (_rife_fetch_f16(flow_prev + 3 * HWf, ftap) + _rife_fetch_f16(b_last_out + 3 * HWf, ftap)) * flow_mul_y;
        logit = _rife_fetch_f16(b_last_out + 4 * HWf, ftap);
    }

    const float m = 1.0f / (1.0f + expf(-logit));
    const float inv_m = 1.0f - m;
    const _RifeBilinTap tap0 = _rife_make_tap(H, W, (float)x + f0x, (float)y + f0y);
    const _RifeBilinTap tap1 = _rife_make_tap(H, W, (float)x + f1x, (float)y + f1y);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v0 = _rife_fetch_f16(img0 + (size_t)c * HW, tap0);
        const float v1 = _rife_fetch_f16(img1 + (size_t)c * HW, tap1);
        out_rgb[(size_t)c * HW + idx] = m * v0 + inv_m * v1;
    }
}
