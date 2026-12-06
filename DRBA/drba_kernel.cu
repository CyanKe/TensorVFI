// DRBA 用的逐像素 timestep 内核（零拷贝版本）。
//
// 输入 flow 是 RIFE flow 引擎的输出（1×4×Hp×Wp planar）：
//   [0:2] = 锚在中点、指向 frame_a 的位移；[2:4] = 指向 frame_b 的位移
// prev_mag 是上一个间隙的 |flow→b|，也就是"往回走"的那半帧运动量。
//
// 每个间隙只需要一次 flow 推理：本间隙的 |flow→b| 当 d12，
// 上一次留下来的 |flow→b| 当 d10（两者都是"半帧位移"，量纲一致），
// 于是 drm = d10/(d10+d12) 直接写进 RIFE 输入张量的第 6 通道——
// 不落盘、不回主存、不额外搬一次显存。
//
// ratio10：去重/调度模式下两个间隙跨越的源帧数可能不同（一个丢了帧），
// 把 d10 按帧距比例缩放，比值才可比。

extern "C" __global__ void drm_timestep(
        const float* __restrict__ flow,
        float* __restrict__ prev_mag,
        float* __restrict__ input,
        int plane,
        float ratio10) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const float fx = flow[2 * plane + idx];
    const float fy = flow[3 * plane + idx];
    const float d12 = sqrtf(fx * fx + fy * fy) + 1e-4f;
    const float d10 = prev_mag[idx] * ratio10;
    const float drm = d10 / (d10 + d12);
    input[6 * plane + idx] = drm;
    prev_mag[idx] = d12;
}

// 强度：把 drm 相对 0.5 的偏离按 scale 缩放。
//   scale = 0   → 恒为 0.5（等于完全关闭 DRBA）
//   scale = 1   → 官方 DRBA 原值
//   scale > 1   → 冻结/前推更硬（可能过冲，上限 1.5 左右合理）
extern "C" __global__ void drm_scale(float* __restrict__ input, int plane, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const float t = 0.5f + scale * (input[6 * plane + idx] - 0.5f);
    input[6 * plane + idx] = fminf(fmaxf(t, 0.0f), 1.0f);
}

// 只在需要"硬冻结"时用：把 drm 往 0 压（drm^gamma）。
extern "C" __global__ void drm_sharpen(float* input, int plane, float gamma) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    input[6 * plane + idx] = powf(fmaxf(input[6 * plane + idx], 1e-6f), gamma);
}

// 一个间隙要插 h>1 帧时（非整数倍率，比如 25→60），DRM 只有一张，
// 不能给 h 帧都用同一个 timestep（会插出重复帧）。把标称位置 alpha=(k+1)/(h+1)
// 和 DRM 的偏移量合起来：t = clamp(drm + alpha - 0.5)。
// h=1 时 alpha=0.5，退化成 t=drm，与不调这个内核完全等价。
extern "C" __global__ void drm_offset(float* input, int plane, float delta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    float t = input[6 * plane + idx] + delta;
    input[6 * plane + idx] = fminf(fmaxf(t, 0.0f), 1.0f);
}
