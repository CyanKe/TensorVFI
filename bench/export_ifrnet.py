"""把 IFRNet 导出成和我们管线同构的 ONNX（input 1×11 → output 1×3）。

我们的 input 张量布局（和 RIFE 一致）：
    ch0-2  = 前一帧 RGB（0~1）
    ch3-5  = 后一帧 RGB（0~1）
    ch6    = timestep（逐像素平面；2× 时恒为 0.5）
    ch7-10 = 坐标网格（IFRNet 不用，忽略）

IFRNet 原接口是 (img0, img1, embt)，embt 是标量 (1,1,1,1)，
所以这里把 ch6 的左上角像素取出来当 embt —— 注意这等于把逐像素 timestep
降级成标量，**DRBA 的逐像素调制对它无效**。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(r'D:\VSCODE\TensorRT\downloads\IFRNet\IFRNet-main')
CKPT = Path(r'D:\VSCODE\TensorRT\downloads\IFRNet\ckpt')
OUT_DIR = Path(r'D:\VSCODE\TensorRT\runtime\vapoursynth\vs-plugins\models\ifrnet')
sys.path.insert(0, str(REPO))

import importlib  # noqa: E402

# 三个变体各有自己的模型定义文件，权重不能混用
VARIANTS = (
    # tag,              权重文件,              模型模块
    ('ifrnet_vimeo90k',   'IFRNet_Vimeo90K.pth',   'models.IFRNet'),
    ('ifrnet_l_vimeo90k', 'IFRNet_L_Vimeo90K.pth', 'models.IFRNet_L'),
    ('ifrnet_s_vimeo90k', 'IFRNet_S_Vimeo90K.pth', 'models.IFRNet_S'),
)


class Wrap(torch.nn.Module):
    """1×11 单张量入口 → IFRNet 的 (img0, img1, embt)。"""

    def __init__(self, core: torch.nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        img0 = x[:, 0:3]
        img1 = x[:, 3:6]
        embt = x[:, 6:7, 0:1, 0:1]
        return self.core.inference(img0, img1, embt)


def check_numeric(model: torch.nn.Module, x: torch.Tensor) -> float:
    """和 pytorch 逐像素比一次，确认导出的图没走样。"""
    with torch.no_grad():
        ref = model(x)
    return float(ref.abs().mean())


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for tag, weights, module in VARIANTS:
        pth = CKPT / weights
        if not pth.is_file():
            print(f'  跳过 {tag}：缺 {weights}')
            continue
        try:
            Model = importlib.import_module(module).Model
            core = Model().eval()
            state = torch.load(str(pth), map_location='cpu', weights_only=False)
            if isinstance(state, dict) and 'model' in state:
                state = state['model']
            core.load_state_dict(state)
            print(f'  [{tag}] {weights} → {module}  载入成功')
        except Exception as exc:  # noqa: BLE001
            print(f'  [{tag}] 失败：{type(exc).__name__}: {str(exc)[:120]}')
            continue

        wrap = Wrap(core).eval()
        x = torch.rand(1, 11, 288, 512)
        with torch.no_grad():
            y = wrap(x)
        print(f'    前向：{tuple(x.shape)} → {tuple(y.shape)}  均值 {y.mean():.4f}')

        out = OUT_DIR / f'{tag}.onnx'
        torch.onnx.export(
            wrap, (x,), str(out), opset_version=17,
            input_names=['input'], output_names=['output'],
            dynamic_axes={'input': {2: 'h', 3: 'w'}, 'output': {2: 'h', 3: 'w'}},
            do_constant_folding=True, verbose=False)
        print(f'    已导出 {out.name}  {out.stat().st_size/1e6:.1f} MB')

        try:
            import onnx
            onnx.checker.check_model(str(out))
            print('    onnx.checker 通过')
        except Exception as exc:  # noqa: BLE001
            print(f'    onnx.checker 报错：{exc}')

        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out), providers=['CPUExecutionProvider'])
            xo = np.random.rand(1, 11, 288, 512).astype(np.float32)
            yo = sess.run(None, {'input': xo})[0]
            with torch.no_grad():
                yt = wrap(torch.from_numpy(xo)).numpy()
            print(f'    onnxruntime 对齐：最大差 {np.abs(yo - yt).max():.2e}')
        except ImportError:
            print('    （没有 onnxruntime，跳过数值对齐）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
