#include <math.h>
#include <stdint.h>

extern "C" {

// Forward bilinear splatting for GIMM-VFI `linear-zeroeps` mode:
//   tenIn:     [C, H, W] float32 (C=16 for pixel_latent)
//   tenFlow:   [2, H, W] float32 (dx, dy)
//   tenMetric: [1, H, W] float32 (linear weights)
//   t_scale:   float32 scalar (cur_t for f01, 1-cur_t for f10)
//   outAccum:  [C+1, H, W] float32 (MUST be zero-initialized before launch)
__global__ void softsplat_linear_accum_f32(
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
    if (!isfinite(m)) return;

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

    // Accumulate weight channel at C
    float* norm_plane = outAccum + C * HW;
    if (v00) atomicAdd(&norm_plane[o00], m * w00);
    if (v10) atomicAdd(&norm_plane[o10], m * w10);
    if (v01) atomicAdd(&norm_plane[o01], m * w01);
    if (v11) atomicAdd(&norm_plane[o11], m * w11);

    // Accumulate feature channels 0..C-1
    for (int c = 0; c < C; ++c) {
        const float v = tenIn[c * HW + idx] * m;
        float* dst = outAccum + c * HW;
        if (v00) atomicAdd(&dst[o00], v * w00);
        if (v10) atomicAdd(&dst[o10], v * w10);
        if (v01) atomicAdd(&dst[o01], v * w01);
        if (v11) atomicAdd(&dst[o11], v * w11);
    }
}

__global__ void softsplat_zeroeps_norm_f32(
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

// Convert HWC uint8 BGR -> padded NCHW float32 RGB [0, 1] (zero-pad bottom/right)
__global__ void bgr_u8_to_rgb_nchw_pad_f32(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    const int H,
    const int W,
    const int H_pad,
    const int W_pad
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW_pad = H_pad * W_pad;
    if (idx >= HW_pad) return;
    const int y = idx / W_pad;
    const int x = idx % W_pad;
    // Clamp edge replication (matches InputPadder replicate/border or zero; replicate avoids edge artifacts)
    const int sy = (y < H) ? y : (H - 1);
    const int sx = (x < W) ? x : (W - 1);
    const int s_off = (sy * W + sx) * 3;
    const float scale = 1.0f / 255.0f;
    dst[0 * HW_pad + idx] = (float)src[s_off + 2] * scale; // R
    dst[1 * HW_pad + idx] = (float)src[s_off + 1] * scale; // G
    dst[2 * HW_pad + idx] = (float)src[s_off + 0] * scale; // B
}

// Bilinear resize NCHW float32 [3, H_in, W_in] -> [3, H_out, W_out] (align_corners=False)
__global__ void bilinear_resize_rgb_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int H_in,
    const int W_in,
    const int H_out,
    const int W_out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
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

// Convert NCHW float32 RGB [0, 1] (H_pad x W_pad) -> cropped HWC uint8 BGR (H x W)
__global__ void rgb_nchw_to_bgr_u8_crop(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int H,
    const int W,
    const int H_pad,
    const int W_pad
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = H * W;
    if (idx >= HW) return;
    const int y = idx / W;
    const int x = idx % W;
    const int s_idx = y * W_pad + x;
    const int HW_pad = H_pad * W_pad;
    float r = fminf(fmaxf(src[0 * HW_pad + s_idx], 0.0f), 1.0f) * 255.0f + 0.5f;
    float g = fminf(fmaxf(src[1 * HW_pad + s_idx], 0.0f), 1.0f) * 255.0f + 0.5f;
    float b = fminf(fmaxf(src[2 * HW_pad + s_idx], 0.0f), 1.0f) * 255.0f + 0.5f;
    const int d_off = idx * 3;
    dst[d_off + 0] = (uint8_t)b;
    dst[d_off + 1] = (uint8_t)g;
    dst[d_off + 2] = (uint8_t)r;
}

} // extern "C"
