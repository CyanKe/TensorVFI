"""Export modular, resolution-decoupled GIMM-VFI-R-P ONNX & TensorRT FP16 engines:
  1. gimm_head_{Wds}x{Hds}_fp16.engine   (RAFT B=2 it=8 + cproj + norm + splat_weights + cnn_encoder)
  2. gimm_core_{Wds}x{Hds}_fp16.engine   (res_conv + HypoNet + BidirCorr + AMT init/upd4/final, arbitrary t!)
  3. gimm_combine_dyn_fp16.engine        (Dynamic 720p~4K output x 272p~544p internal multi-flow combine!)

Builds both:
  - Quality core: 960x544 (universal for 720p/1080p/2K/4K)
  - Fast core:    480x272 (universal for 1080p/2K/4K)
  - Combine dyn:  1 engine for all output resolutions 720p..4K
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BENCH_ROOT = Path(__file__).resolve().parent
GIMM_DIR = BENCH_ROOT / "third_party" / "GIMM-VFI"
MODELS_DIR = BENCH_ROOT / "models" / "gimm_modular_trt"
TRTEXEC = Path(r"D:\VSCODE\TensorRT\runtime\vapoursynth\vs-plugins\vsmlrt-cuda\trtexec.exe")
TIMING_CACHE = Path(r"D:\VSCODE\TensorRIFE\cache\engines\_timing.cache")

if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))
from torch_softsplat import softsplat as torch_softsplat_fn


def broadcast_warp(img: torch.Tensor, flow: torch.Tensor, lx: torch.Tensor, ly: torch.Tensor, w: int, h: int) -> torch.Tensor:
    gx = lx + flow[:, 0:1] * (2.0 / float(w - 1))
    gy = ly + flow[:, 1:2] * (2.0 / float(h - 1))
    g = torch.cat([gx, gy], dim=1).permute(0, 2, 3, 1)
    return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)


class GimmHeadModule(nn.Module):
    """RAFT B=2 (it=8) + amt_cproj + normalize_flow + cal_splatting_weights + cnn_encoder."""

    def __init__(self, model, h_ds: int, w_ds: int, iters: int = 8):
        super().__init__()
        self.raft = model.flow_estimator
        self.amt_second_last_cproj = model.amt_second_last_cproj
        self.amt_last_cproj = model.amt_last_cproj
        self.amt_fproj = model.amt_fproj
        self.g_filter = model.g_filter
        self.alpha_fe = model.alpha_fe
        self.alpha_v = model.alpha_v
        self.cnn_encoder = model.cnn_encoder
        self.iters = iters
        self.h_ds = h_ds
        self.w_ds = w_ds
        self.ht = h_ds // 8
        self.wd = w_ds // 8

        r = self.raft.corr_radius
        dx = torch.linspace(-r, r, 2 * r + 1)
        dy = torch.linspace(-r, r, 2 * r + 1)
        delta = torch.stack(torch.meshgrid(dy, dx, indexing="ij"), dim=-1).view(1, 2 * r + 1, 2 * r + 1, 2)
        self.register_buffer("delta_lvl", delta)

        cy, cx = torch.meshgrid(torch.arange(self.ht), torch.arange(self.wd), indexing="ij")
        c0 = torch.stack([cx, cy], dim=0).float().unsqueeze(0).repeat(2, 1, 1, 1)
        self.register_buffer("coords0", c0)
        self.scale = 1.0 / math.sqrt(256.0)

        self.register_buffer("lx_ds", torch.linspace(-1.0, 1.0, w_ds).view(1, 1, 1, w_ds))
        self.register_buffer("ly_ds", torch.linspace(-1.0, 1.0, h_ds).view(1, 1, h_ds, 1))
        # Convert 3D gaussian filter [1,1,1,3,3] into 2D depthwise [4,1,3,3] for clean ONNX/TRT conv2d!
        k2d = model.g_filter.detach().reshape(1, 1, 3, 3).repeat(4, 1, 1, 1)
        self.register_buffer("g_filter_2d", k2d)

    def _sample_corr(self, corr_lvl: torch.Tensor, coords: torch.Tensor, wl: int, hl: int) -> torch.Tensor:
        xgrid = 2.0 * coords[..., 0] / float(wl - 1) - 1.0
        ygrid = 2.0 * coords[..., 1] / float(hl - 1) - 1.0
        grid = torch.stack([xgrid, ygrid], dim=-1)
        return F.grid_sample(corr_lvl, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    def forward(self, im0_ds: torch.Tensor, im1_ds: torch.Tensor):
        imgs_b2 = torch.cat([2.0 * im0_ds - 1.0, 2.0 * im1_ds - 1.0], dim=0)
        fmap_b2 = self.raft.fnet(imgs_b2)
        fmap0 = fmap_b2[0:1]
        fmap1 = fmap_b2[1:2]

        cnet_b2, feats_b2 = self.raft.cnet(imgs_b2, return_feature=True)
        net_b2, inp_b2 = torch.split(cnet_b2, [self.raft.hidden_dim, self.raft.context_dim], dim=1)
        net_b2 = torch.tanh(net_b2)
        inp_b2 = torch.relu(inp_b2)

        ht, wd = self.ht, self.wd
        f0_flat = fmap0.reshape(1, 256, ht * wd)
        f1_flat = fmap1.reshape(1, 256, ht * wd)
        corr_01 = torch.matmul(f0_flat.transpose(1, 2), f1_flat).reshape(1, ht, wd, 1, ht, wd) * self.scale
        corr_10 = corr_01.permute(0, 4, 5, 3, 1, 2).contiguous()

        c01 = corr_01.reshape(ht * wd, 1, ht, wd)
        c10 = corr_10.reshape(ht * wd, 1, ht, wd)
        c_lvl0 = torch.cat([c01, c10], dim=0)
        c_lvl1 = F.avg_pool2d(c_lvl0, 2, stride=2)
        c_lvl2 = F.avg_pool2d(c_lvl1, 2, stride=2)
        c_lvl3 = F.avg_pool2d(c_lvl2, 2, stride=2)
        pyrs = [(c_lvl0, wd, ht), (c_lvl1, wd // 2, ht // 2), (c_lvl2, wd // 4, ht // 4), (c_lvl3, wd // 8, ht // 8)]

        coords1 = self.coords0
        up_mask = None
        for _ in range(self.iters):
            cp = coords1.permute(0, 2, 3, 1).reshape(2 * ht * wd, 1, 1, 2)
            out_pyr = []
            for lvl, (cl, wl, hl) in enumerate(pyrs):
                cent = cp * (1.0 / float(2 ** lvl))
                s = self._sample_corr(cl, cent + self.delta_lvl, wl, hl)
                out_pyr.append(s.reshape(2, ht, wd, 81))
            corr = torch.cat(out_pyr, dim=-1).permute(0, 3, 1, 2).contiguous()
            flow = coords1 - self.coords0
            net_b2, up_mask, delta_flow = self.raft.update_block(net_b2, inp_b2, corr, flow)
            coords1 = coords1 + delta_flow

        flow_low = coords1 - self.coords0
        mask = torch.softmax(up_mask.reshape(2, 1, 9, 8, 8, ht, wd), dim=2)
        up_flow = F.unfold(8.0 * flow_low, kernel_size=3, padding=1).reshape(2, 2, 9, 1, 1, ht, wd)
        up_flow = torch.sum(mask * up_flow, dim=2).permute(0, 1, 4, 2, 5, 3).reshape(2, 2, self.h_ds, self.w_ds)

        f01 = up_flow[0:1]
        f10 = up_flow[1:2]

        # Project features for AMT
        f0_0 = self.amt_second_last_cproj(feats_b2[1][0:1])
        f0_1 = self.amt_last_cproj(feats_b2[2][0:1])
        f1_0 = self.amt_second_last_cproj(feats_b2[1][1:2])
        f1_1 = self.amt_last_cproj(feats_b2[2][1:2])
        p_fmap0 = self.amt_fproj(fmap0)
        p_fmap1 = self.amt_fproj(fmap1)

        # Normalize flows (exact match to normalize_flow)
        pair_f = torch.cat([f01, -f10], dim=1)  # [1, 4, H, W]
        flow_scaler = torch.amax(torch.abs(pair_f), dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        nf0 = (f01 / flow_scaler + 1.0) * 0.5
        nf1 = (-f10 / flow_scaler + 1.0) * 0.5

        # Splatting weights (exact match to cal_splatting_weights using 2D depthwise conv)
        rf_b2 = up_flow  # [2, 2, H, W]
        padded_rf = F.pad(torch.cat([rf_b2 * rf_b2, rf_b2], dim=1), (1, 1, 1, 1), mode="reflect")
        filt = F.conv2d(padded_rf, self.g_filter_2d, groups=4)
        sq_mean, mean_sq = filt[:, :2], filt[:, 2:]
        var = torch.sqrt((sq_mean - mean_sq * mean_sq).clamp(min=1e-9)).mean(dim=1, keepdim=True)
        var01, var10 = var[0:1], var[1:2]

        f01_warp = -broadcast_warp(f10, f01, self.lx_ds, self.ly_ds, self.w_ds, self.h_ds)
        f10_warp = -broadcast_warp(f01, f10, self.lx_ds, self.ly_ds, self.w_ds, self.h_ds)
        err01 = torch.abs(f01_warp - f01).mean(dim=1, keepdim=True)
        err10 = torch.abs(f10_warp - f10).mean(dim=1, keepdim=True)

        w1 = 1.0 / (1.0 + err01 * self.alpha_fe) + 1.0 / (1.0 + var01 * self.alpha_v)
        w2 = 1.0 / (1.0 + err10 * self.alpha_fe) + 1.0 / (1.0 + var10 * self.alpha_v)

        pl0 = self.cnn_encoder(nf0)
        pl1 = self.cnn_encoder(nf1)

        return f01, f10, w1, w2, pl0, pl1, flow_scaler, f0_0, f0_1, f1_0, f1_1, p_fmap0, p_fmap1


class GimmCoreModule(nn.Module):
    """res_conv + Conv1x1 HypoNet + BidirCorr + AMT Init/Update4/Final at fixed (H_ds, W_ds).
    Supports arbitrary timestep t_val [1, 1, 1, 1]!
    """

    def __init__(self, model, h_ds: int, w_ds: int):
        super().__init__()
        self.res_conv = model.res_conv
        self.amt_init_decoder = model.amt_init_decoder
        self.amt_update4_low = model.amt_update4_low
        self.amt_update4_high = model.amt_update4_high
        self.amt_final_decoder = model.amt_final_decoder
        self.h_ds = h_ds
        self.w_ds = w_ds
        self.h4 = h_ds // 4
        self.w4 = w_ds // 4
        self.ht = h_ds // 8
        self.wd = w_ds // 8
        self.scale = 1.0 / math.sqrt(256.0)

        # Convert HypoNet SIREN MLP into 1x1 Conv2d layers (zero transpose/reshape overhead!)
        hn = model.hyponet
        self.hypo_convs = nn.ModuleList()
        for idx in range(hn.config.n_layer):
            p = hn.params_dict[f"linear_wb{idx}"].detach()
            w = p[:-1, :].t().contiguous()  # [out, in]
            b = p[-1, :].contiguous()
            if hn.normalize_weight:
                w = F.normalize(w, dim=1)
            conv = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=1, bias=True)
            conv.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
            conv.bias.data.copy_(b)
            self.hypo_convs.append(conv)
        self.siren_w0 = float(hn.config.activation.siren_w0)
        self.output_bias = float(hn.output_bias)

        # Spatial coords (y, x) in [-1, 1] matching CoordSampler3D exactly
        cy_s = -1.0 + 2.0 * (0.5 + torch.arange(h_ds).float()) / float(h_ds)
        cx_s = -1.0 + 2.0 * (0.5 + torch.arange(w_ds).float()) / float(w_ds)
        yy, xx = torch.meshgrid(cy_s, cx_s, indexing="ij")
        self.register_buffer("yx_coord", torch.stack([yy, xx], dim=0).unsqueeze(0))  # [1, 2, H_ds, W_ds]

        # BidirCorr lookup buffers
        r = 4
        dx = torch.linspace(-r, r, 2 * r + 1)
        dy = torch.linspace(-r, r, 2 * r + 1)
        self.register_buffer("delta_lvl", torch.stack(torch.meshgrid(dy, dx, indexing="ij"), dim=-1).view(1, 2 * r + 1, 2 * r + 1, 2))
        cy8, cx8 = torch.meshgrid(torch.arange(self.ht), torch.arange(self.wd), indexing="ij")
        self.register_buffer("lookup_coord", torch.stack([cx8, cy8], dim=0).float().unsqueeze(0))

        # Static 1D warp grids for 1/4 and 1/1 ds scales
        self.register_buffer("lx_4", torch.linspace(-1.0, 1.0, self.w4).view(1, 1, 1, self.w4))
        self.register_buffer("ly_4", torch.linspace(-1.0, 1.0, self.h4).view(1, 1, self.h4, 1))
        self.register_buffer("lx_ds", torch.linspace(-1.0, 1.0, self.w_ds).view(1, 1, 1, self.w_ds))
        self.register_buffer("ly_ds", torch.linspace(-1.0, 1.0, self.h_ds).view(1, 1, self.h_ds, 1))

    def _sample_corr(self, corr_lvl: torch.Tensor, coords: torch.Tensor, wl: int, hl: int) -> torch.Tensor:
        xgrid = 2.0 * coords[..., 0] / float(wl - 1) - 1.0
        ygrid = 2.0 * coords[..., 1] / float(hl - 1) - 1.0
        grid = torch.stack([xgrid, ygrid], dim=-1)
        return F.grid_sample(corr_lvl, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    def forward(
        self,
        im0_ds: torch.Tensor,       # [1, 3, H_ds, W_ds] in [0, 1]
        im1_ds: torch.Tensor,       # [1, 3, H_ds, W_ds] in [0, 1]
        pl0: torch.Tensor,          # [1, 16, H_ds, W_ds]
        pl1: torch.Tensor,          # [1, 16, H_ds, W_ds]
        tp0: torch.Tensor,          # [1, 16, H_ds, W_ds] (splatted)
        tp1: torch.Tensor,          # [1, 16, H_ds, W_ds] (splatted)
        flow_scaler: torch.Tensor,  # [1, 1, 1, 1]
        f0_0: torch.Tensor,         # [1, 128, H_ds/4, W_ds/4]
        f0_1: torch.Tensor,         # [1, 256, H_ds/8, W_ds/8]
        f1_0: torch.Tensor,         # [1, 128, H_ds/4, W_ds/4]
        f1_1: torch.Tensor,         # [1, 256, H_ds/8, W_ds/8]
        p_fmap0: torch.Tensor,      # [1, 256, H_ds/8, W_ds/8]
        p_fmap1: torch.Tensor,      # [1, 256, H_ds/8, W_ds/8]
        t_val: torch.Tensor,        # [1, 1, 1, 1] scalar timestep in (0, 1)
    ):
        # 1) res_conv + Conv1x1 HypoNet
        tp = torch.cat([tp0, tp1], dim=1)
        tp = tp + self.res_conv(torch.cat([pl0, pl1, tp], dim=1))
        t_plane = t_val.expand(1, 1, self.h_ds, self.w_ds)
        h = torch.cat([tp, t_plane, self.yx_coord], dim=1)  # [1, 35, H_ds, W_ds]
        n_layers = len(self.hypo_convs)
        for idx, conv in enumerate(self.hypo_convs):
            h = conv(h)
            if idx < n_layers - 1:
                h = torch.sin(self.siren_w0 * h)
        norm_flow_t = h + self.output_bias
        cur_flow_t = (norm_flow_t * 2.0 - 1.0) * flow_scaler

        # 2) BidirCorr pyramid on p_fmap0 / p_fmap1
        ht, wd = self.ht, self.wd
        f0_flat = p_fmap0.reshape(1, 256, ht * wd)
        f1_flat = p_fmap1.reshape(1, 256, ht * wd)
        corr_01 = torch.matmul(f0_flat.transpose(1, 2), f1_flat).reshape(1, ht, wd, 1, ht, wd) * self.scale
        corr_10 = corr_01.permute(0, 4, 5, 3, 1, 2).contiguous()
        c0 = corr_01.reshape(ht * wd, 1, ht, wd)
        cT0 = corr_10.reshape(ht * wd, 1, ht, wd)
        pyr0 = [(c0, wd, ht)]
        pyrT = [(cT0, wd, ht)]
        for lvl in range(1, 4):
            c0 = F.avg_pool2d(c0, 2, stride=2)
            cT0 = F.avg_pool2d(cT0, 2, stride=2)
            pyr0.append((c0, wd // (2 ** lvl), ht // (2 ** lvl)))
            pyrT.append((cT0, wd // (2 ** lvl), ht // (2 ** lvl)))

        # 3) AMT Init Decoder at 1/4 ds
        img0 = 2.0 * im0_ds - 1.0
        img1 = 2.0 * im1_ds - 1.0
        ft0_f = cur_flow_t * (-t_val)
        ft1_f = cur_flow_t * (1.0 - t_val)
        flow0_in4 = 0.25 * F.interpolate(ft0_f, size=(self.h4, self.w4), mode="bilinear", align_corners=False)
        flow1_in4 = 0.25 * F.interpolate(ft1_f, size=(self.h4, self.w4), mode="bilinear", align_corners=False)

        u0 = self.amt_init_decoder.upsample(f0_1)
        u1 = self.amt_init_decoder.upsample(f1_1)
        u0_w = broadcast_warp(u0, flow0_in4, self.lx_4, self.ly_4, self.w4, self.h4)
        u1_w = broadcast_warp(u1, flow1_in4, self.lx_4, self.ly_4, self.w4, self.h4)
        im0_4 = F.interpolate(img0, size=(self.h4, self.w4), mode="bilinear", align_corners=False)
        im1_4 = F.interpolate(img1, size=(self.h4, self.w4), mode="bilinear", align_corners=False)
        im0_4w = broadcast_warp(im0_4, flow0_in4, self.lx_4, self.ly_4, self.w4, self.h4)
        im1_4w = broadcast_warp(im1_4, flow1_in4, self.lx_4, self.ly_4, self.w4, self.h4)
        init_in = torch.cat([u0_w, u1_w, flow0_in4, flow1_in4, im0_4, im1_4, im0_4w, im1_4w], dim=1)
        init_out = self.amt_init_decoder.convblock(init_in)
        ft_4 = init_out[:, 4:]
        flow0_4 = flow0_in4 + init_out[:, 0:2]
        flow1_4 = flow1_in4 + init_out[:, 2:4]
        mask_4, ft_4 = ft_4[:, :1], ft_4[:, 1:]

        # 4) BidirCorr lookup at 1/8 ds + amt_update4_low & high
        f0_8 = 0.5 * F.interpolate(flow0_4, size=(ht, wd), mode="bilinear", align_corners=False)
        f1_8 = 0.5 * F.interpolate(flow1_4, size=(ht, wd), mode="bilinear", align_corners=False)
        c_q0 = (self.lookup_coord + f1_8 / (1.0 - t_val)).permute(0, 2, 3, 1).reshape(ht * wd, 1, 1, 2)
        c_q1 = (self.lookup_coord + f0_8 / t_val).permute(0, 2, 3, 1).reshape(ht * wd, 1, 1, 2)
        out_p0, out_pT = [], []
        for lvl in range(4):
            inv_s = 1.0 / float(2 ** lvl)
            cl0, wl, hl = pyr0[lvl]
            clT, _, _ = pyrT[lvl]
            out_p0.append(self._sample_corr(cl0, c_q0 * inv_s + self.delta_lvl, wl, hl).reshape(1, ht, wd, 81))
            out_pT.append(self._sample_corr(clT, c_q1 * inv_s + self.delta_lvl, wl, hl).reshape(1, ht, wd, 81))
        corr0 = torch.cat(out_p0, dim=-1).permute(0, 3, 1, 2)
        corr1 = torch.cat(out_pT, dim=-1).permute(0, 3, 1, 2)
        corr_4 = torch.cat([corr0, corr1], dim=1)
        flow_lr = torch.cat([f0_8, f1_8], dim=1)

        df4, dfl4 = self.amt_update4_low(ft_4, flow_lr, corr_4)
        flow0_4 = flow0_4 + dfl4[:, :2]
        flow1_4 = flow1_4 + dfl4[:, 2:4]
        ft_4 = ft_4 + df4

        corr_4_up = F.interpolate(corr_4, size=(self.h4, self.w4), mode="bilinear", align_corners=False)
        df4, dfl4 = self.amt_update4_high(ft_4, torch.cat([flow0_4, flow1_4], dim=1), corr_4_up)
        flow0_4 = flow0_4 + dfl4[:, :2]
        flow1_4 = flow1_4 + dfl4[:, 2:4]
        ft_4 = ft_4 + df4

        # 5) AMT Final Decoder at 1/1 ds (H_ds, W_ds)
        fd0 = self.amt_final_decoder.upsample(f0_0)
        fd1 = self.amt_final_decoder.upsample(f1_0)
        fl0 = 4.0 * F.interpolate(flow0_4, size=(self.h_ds, self.w_ds), mode="bilinear", align_corners=False)
        fl1 = 4.0 * F.interpolate(flow1_4, size=(self.h_ds, self.w_ds), mode="bilinear", align_corners=False)
        ft_up = F.interpolate(ft_4, size=(self.h_ds, self.w_ds), mode="bilinear", align_corners=False)
        m_up = F.interpolate(mask_4, size=(self.h_ds, self.w_ds), mode="bilinear", align_corners=False)

        fd0_w = broadcast_warp(fd0, fl0, self.lx_ds, self.ly_ds, self.w_ds, self.h_ds)
        fd1_w = broadcast_warp(fd1, fl1, self.lx_ds, self.ly_ds, self.w_ds, self.h_ds)
        w_im0 = broadcast_warp(img0, fl0, self.lx_ds, self.ly_ds, self.w_ds, self.h_ds)
        w_im1 = broadcast_warp(img1, fl1, self.lx_ds, self.ly_ds, self.w_ds, self.h_ds)

        fin_in = torch.cat([ft_up, fd0_w, fd1_w, fl0, fl1, m_up, img0, img1, w_im0, w_im1], dim=1)
        out = self.amt_final_decoder.convblock(fin_in)
        d_fl0, d_fl1, d_m, img_res = out[:, 0:6], out[:, 6:12], out[:, 12:15], out[:, 15:24]

        mask_3 = torch.sigmoid(d_m + torch.cat([m_up, m_up, m_up], dim=1))
        flow0_3 = d_fl0 + torch.cat([fl0, fl0, fl0], dim=1)
        flow1_3 = d_fl1 + torch.cat([fl1, fl1, fl1], dim=1)
        return flow0_3, flow1_3, mask_3, img_res


class GimmCombineDynModule(nn.Module):
    """Dynamic-resolution final multi_flow_combine: works for ANY 720p..4K output x ANY 272p..544p internal!"""

    def __init__(self, model):
        super().__init__()
        self.comb_block = model.amt_comb_block

    def forward(
        self,
        im0_full: torch.Tensor,   # [1, 3, H, W] in [0, 1]
        im1_full: torch.Tensor,   # [1, 3, H, W] in [0, 1]
        flow0_3: torch.Tensor,    # [1, 6, H_ds, W_ds]
        flow1_3: torch.Tensor,    # [1, 6, H_ds, W_ds]
        mask_3: torch.Tensor,     # [1, 3, H_ds, W_ds]
        img_res: torch.Tensor,    # [1, 9, H_ds, W_ds]
        lx_full: torch.Tensor,    # [1, 1, 1, W] linspace(-1, 1, W)
        ly_full: torch.Tensor,    # [1, 1, H, 1] linspace(-1, 1, H)
        norm_scale: torch.Tensor, # [1, 2, 1, 1]: [ (W/W_ds)*(2/(W-1)), (H/H_ds)*(2/(H-1)) ]
    ) -> torch.Tensor:
        H = im0_full.shape[2]
        W = im0_full.shape[3]
        u_f0 = F.interpolate(flow0_3, size=(H, W), mode="bilinear", align_corners=False).reshape(3, 2, H, W)
        u_f1 = F.interpolate(flow1_3, size=(H, W), mode="bilinear", align_corners=False).reshape(3, 2, H, W)
        u_m = F.interpolate(mask_3, size=(H, W), mode="bilinear", align_corners=False).reshape(3, 1, H, W)
        u_r = F.interpolate(img_res, size=(H, W), mode="bilinear", align_corners=False).reshape(3, 3, H, W)

        # Normalized grid warp (zero shape-scalar TracerWarning!)
        g0x = lx_full + u_f0[:, 0:1] * norm_scale[:, 0:1]
        g0y = ly_full + u_f0[:, 1:2] * norm_scale[:, 1:2]
        g0 = torch.cat([g0x, g0y], dim=1).permute(0, 2, 3, 1)

        g1x = lx_full + u_f1[:, 0:1] * norm_scale[:, 0:1]
        g1y = ly_full + u_f1[:, 1:2] * norm_scale[:, 1:2]
        g1 = torch.cat([g1x, g1y], dim=1).permute(0, 2, 3, 1)

        f_i0 = (2.0 * im0_full - 1.0).expand(3, 3, H, W)
        f_i1 = (2.0 * im1_full - 1.0).expand(3, 3, H, W)
        w0 = F.grid_sample(f_i0, g0, mode="bilinear", padding_mode="border", align_corners=True)
        w1 = F.grid_sample(f_i1, g1, mode="bilinear", padding_mode="border", align_corners=True)

        warps = u_m * w0 + (1.0 - u_m) * w1 + u_r  # [3, 3, H, W]
        res = self.comb_block(warps.reshape(1, 9, H, W))
        pred = (warps.mean(dim=0, keepdim=True) + res + 1.0) * 0.5
        return torch.clamp(pred, 0.0, 1.0)


def build_trt(onnx_path: Path, eng_path: Path, extra_args: list[str] | None = None) -> float:
    cmd = [
        str(TRTEXEC),
        f"--onnx={onnx_path}",
        f"--saveEngine={eng_path}",
        f"--timingCacheFile={TIMING_CACHE}",
        "--fp16",
        "--memPoolSize=workspace:4096",
        "--builderOptimizationLevel=3",
        "--warmUp=500",
        "--iterations=25",
        "--avgRuns=20",
    ]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    dt = time.perf_counter() - t0
    if res.returncode != 0 or not eng_path.is_file():
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise RuntimeError(f"trtexec failed for {onnx_path.name}")
    gpu_ms = -1.0
    for line in res.stdout.splitlines():
        if "GPU Compute Time:" in line:
            m = re.search(r"mean\s*=\s*([0-9.]+)\s*ms", line)
            if m:
                gpu_ms = float(m.group(1))
    print(f"  [TRT] {eng_path.name:<34} | {eng_path.stat().st_size/1e6:5.1f} MB | build={dt:5.1f}s | GPU mean = {gpu_ms:6.2f} ms", flush=True)
    return gpu_ms


def export_profile(model, w_ds: int, h_ds: int, iters: int = 8) -> tuple[float, float]:
    tag = f"{w_ds}x{h_ds}"
    h4, w4 = h_ds // 4, w_ds // 4
    h8, w8 = h_ds // 8, w_ds // 8

    # 1) Head
    head = GimmHeadModule(model, h_ds, w_ds, iters=iters).eval()
    head_onnx = MODELS_DIR / f"gimm_head_{tag}.onnx"
    with torch.no_grad():
        torch.onnx.export(
            head,
            (torch.zeros(1, 3, h_ds, w_ds), torch.zeros(1, 3, h_ds, w_ds)),
            str(head_onnx),
            opset_version=17,
            input_names=["im0_ds", "im1_ds"],
            output_names=["f01", "f10", "w1", "w2", "pl0", "pl1", "flow_scaler", "f0_0", "f0_1", "f1_0", "f1_1", "p_fmap0", "p_fmap1"],
            do_constant_folding=True,
        )
    t_head = build_trt(head_onnx, MODELS_DIR / f"gimm_head_{tag}_fp16.engine")

    # 2) Core
    core = GimmCoreModule(model, h_ds, w_ds).eval()
    core_onnx = MODELS_DIR / f"gimm_core_{tag}.onnx"
    core_in = (
        torch.zeros(1, 3, h_ds, w_ds), torch.zeros(1, 3, h_ds, w_ds),
        torch.zeros(1, 16, h_ds, w_ds), torch.zeros(1, 16, h_ds, w_ds),
        torch.zeros(1, 16, h_ds, w_ds), torch.zeros(1, 16, h_ds, w_ds),
        torch.ones(1, 1, 1, 1),
        torch.zeros(1, 128, h4, w4), torch.zeros(1, 256, h8, w8),
        torch.zeros(1, 128, h4, w4), torch.zeros(1, 256, h8, w8),
        torch.zeros(1, 256, h8, w8), torch.zeros(1, 256, h8, w8),
        torch.full((1, 1, 1, 1), 0.5),
    )
    with torch.no_grad():
        torch.onnx.export(
            core,
            core_in,
            str(core_onnx),
            opset_version=17,
            input_names=["im0_ds", "im1_ds", "pl0", "pl1", "tp0", "tp1", "flow_scaler", "f0_0", "f0_1", "f1_0", "f1_1", "p_fmap0", "p_fmap1", "t_val"],
            output_names=["flow0_3", "flow1_3", "mask_3", "img_res"],
            do_constant_folding=True,
        )
    t_core = build_trt(core_onnx, MODELS_DIR / f"gimm_core_{tag}_fp16.engine")
    return t_head, t_core


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sys.modules.pop("cupy", None)
    os.chdir(GIMM_DIR)
    gimm_src = str(GIMM_DIR / "src")
    if gimm_src not in sys.path:
        sys.path.insert(0, gimm_src)

    ss_mod = types.ModuleType("models.generalizable_INR.modules.softsplat")
    ss_mod.softsplat = torch_softsplat_fn
    sys.modules["models.generalizable_INR.modules.softsplat"] = ss_mod

    from utils.config import load_config, augment_defaults
    from models import create_model

    cfg = augment_defaults(load_config("configs/gimmvfi/gimmvfi_r_arb.yaml"))
    model, _ = create_model(cfg.arch)
    model.load_state_dict(torch.load("pretrained_ckpt/gimmvfi_r_arb_lpips.pt", map_location="cpu")["state_dict"], strict=True)
    model.eval()

    print("\n=== [1/3] Exporting Quality Core (960x544) ===", flush=True)
    qh, qc = export_profile(model, 960, 544, iters=8)

    print("\n=== [2/3] Exporting Fast Core (480x272) ===", flush=True)
    fh, fc = export_profile(model, 480, 272, iters=8)

    print("\n=== [3/3] Exporting Universal Dynamic Combine (720p..4K x 272p..544p) ===", flush=True)
    comb = GimmCombineDynModule(model).eval()
    comb_onnx = MODELS_DIR / "gimm_combine_dyn.onnx"
    comb_in = (
        torch.zeros(1, 3, 2176, 3840), torch.zeros(1, 3, 2176, 3840),
        torch.zeros(1, 6, 544, 960), torch.zeros(1, 6, 544, 960),
        torch.zeros(1, 3, 544, 960), torch.zeros(1, 9, 544, 960),
        torch.linspace(-1, 1, 3840).view(1, 1, 1, 3840),
        torch.linspace(-1, 1, 2176).view(1, 1, 2176, 1),
        torch.ones(1, 2, 1, 1),
    )
    dyn_axes = {
        "im0_full": {2: "H", 3: "W"}, "im1_full": {2: "H", 3: "W"},
        "flow0_3": {2: "Hds", 3: "Wds"}, "flow1_3": {2: "Hds", 3: "Wds"},
        "mask_3": {2: "Hds", 3: "Wds"}, "img_res": {2: "Hds", 3: "Wds"},
        "lx_full": {3: "W"}, "ly_full": {2: "H"},
        "pred_full": {2: "H", 3: "W"},
    }
    with torch.no_grad():
        torch.onnx.export(
            comb, comb_in, str(comb_onnx), opset_version=17,
            input_names=["im0_full", "im1_full", "flow0_3", "flow1_3", "mask_3", "img_res", "lx_full", "ly_full", "norm_scale"],
            output_names=["pred_full"],
            dynamic_axes=dyn_axes,
            do_constant_folding=True,
        )
    dyn_args = [
        "--minShapes=im0_full:1x3x704x1280,im1_full:1x3x704x1280,flow0_3:1x6x272x480,flow1_3:1x6x272x480,mask_3:1x3x272x480,img_res:1x9x272x480,lx_full:1x1x1x1280,ly_full:1x1x704x1,norm_scale:1x2x1x1",
        "--optShapes=im0_full:1x3x2176x3840,im1_full:1x3x2176x3840,flow0_3:1x6x544x960,flow1_3:1x6x544x960,mask_3:1x3x544x960,img_res:1x9x544x960,lx_full:1x1x1x3840,ly_full:1x1x2176x1,norm_scale:1x2x1x1",
        "--maxShapes=im0_full:1x3x2304x4096,im1_full:1x3x2304x4096,flow0_3:1x6x576x1024,flow1_3:1x6x576x1024,mask_3:1x3x576x1024,img_res:1x9x576x1024,lx_full:1x1x1x4096,ly_full:1x1x2304x1,norm_scale:1x2x1x1",
    ]
    t_comb_4k = build_trt(comb_onnx, MODELS_DIR / "gimm_combine_dyn_fp16.engine", dyn_args)

    print("\n================ MODULAR GIMM-VFI-R-P TENSORRT FP16 SUMMARY (4K) ================")
    print(f"  Quality (960x544): head={qh:.2f}ms + splat~0.5ms + core={qc:.2f}ms + comb4k={t_comb_4k:.2f}ms => TOTAL ~{qh+qc+t_comb_4k+0.5:.1f} ms/f")
    print(f"  Fast    (480x272): head={fh:.2f}ms + splat~0.2ms + core={fc:.2f}ms + comb4k={t_comb_4k:.2f}ms => TOTAL ~{fh+fc+t_comb_4k+0.2:.1f} ms/f")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
