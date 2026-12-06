"""把 DRBA 用的 RIFE 4.26-heavy 的"只出光流"子图导成 ONNX。

官方 DRBA 的 `models/rife.py: calc_flow` 是这样拿 flow 的：

    timestep = 0.5
    f0 = ifnet.encode(a[:, :3]);  f1 = ifnet.encode(b[:, :3])
    flow, _, _ = ifnet.block0(cat(a, b, f0, f1, timestep), None, scale=scale_list[0])

`scale_list[0] = 16/scale`，所以在 1/16 分辨率上算，`IFBlock.forward` 内部会把
结果插值回原分辨率并 `* scale`，输出就是**全分辨率**的 4 通道 flow：
`[:, :2]` = 从 0.5 时刻指向第一帧，`[:, 2:]` = 指向第二帧。

这里只导出 Head + block0，不导后面 4 个 block（那是插值用的，我们已经有 TRT 引擎了）。
QVI 的半程校正在官方实现里用了 softsplat（cupy），不可导出，这一版先跳过。

用法（需要 torch，用你本机已有的 3.10 环境即可）：
    C:\\Users\\Castle25\\AppData\\Local\\Programs\\Python\\Python310\\python.exe DRBA\\export_flow.py
    # 可选参数：--size 1920x1088 --out DRBA/upstream/flow_1920x1088.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / 'upstream'
WEIGHTS = UPSTREAM / 'weights' / 'train_log_rife_426_heavy' / 'flownet.pkl'

sys.path.insert(0, str(UPSTREAM))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from models.rife_426_heavy.IFNet_HDv3 import IFNet  # noqa: E402


class FlowOnly(nn.Module):
    """Head + block0，输入两帧 RGB，输出全分辨率 4 通道 flow。"""

    def __init__(self, ifnet: IFNet, scale: int = 16):
        super().__init__()
        self.ifnet = ifnet
        self.scale = scale

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h, w = a.shape[2], a.shape[3]
        timestep = torch.full((a.shape[0], 1, h, w), 0.5,
                              dtype=a.dtype, device=a.device)
        f0 = self.ifnet.encode(a)
        f1 = self.ifnet.encode(b)
        flow, _, _ = self.ifnet.block0(
            torch.cat((a, b, f0, f1, timestep), 1), None, scale=self.scale)
        return flow


def load_ifnet() -> IFNet:
    if not WEIGHTS.is_file():
        raise SystemExit(f'找不到权重：{WEIGHTS}')
    state = torch.load(str(WEIGHTS), map_location='cpu')
    cleaned = {k.replace('module.', ''): v for k, v in state.items() if 'module.' in k}
    if not cleaned:
        cleaned = state
    net = IFNet().eval()
    missing, unexpected = net.load_state_dict(cleaned, strict=False)
    print(f'  权重加载：missing={len(missing)} unexpected={len(unexpected)}')
    return net


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', default='1920x1088')
    parser.add_argument('--scale', type=int, default=16, help='光流计算缩放（官方用 16）')
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--out', default='')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    width, height = (int(v) for v in args.size.lower().split('x'))
    out = Path(args.out) if args.out else UPSTREAM / f'flow_{width}x{height}.onnx'

    print(f'torch {torch.__version__}  设备 {args.device}')
    net = load_ifnet().to(args.device)
    model = FlowOnly(net, args.scale).to(args.device).eval()

    a = torch.rand(1, 3, height, width, device=args.device)
    b = torch.rand(1, 3, height, width, device=args.device)
    with torch.no_grad():
        ref = model(a, b)
    print(f'  参考输出 shape={tuple(ref.shape)}  '
          f'|flow_a| 均值 {ref[:, :2].abs().mean():.4f}  |flow_b| 均值 {ref[:, 2:].abs().mean():.4f}')

    with torch.no_grad():
        torch.onnx.export(
            model, (a, b), str(out),
            input_names=['frame_a', 'frame_b'],
            output_names=['flow'],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
            # 动态 H/W：一个引擎可以喂任意 16 的倍数尺寸（trtexec 需要 --shapes 才接受）
            dynamic_axes={'frame_a': {2: 'h', 3: 'w'},
                          'frame_b': {2: 'h', 3: 'w'},
                          'flow': {2: 'h', 3: 'w'}},
        )
    print(f'  已导出 {out}  {out.stat().st_size / 1024 / 1024:.1f} MB')
    print(f'  trtexec 形状参数应写：--shapes=frame_a:1x3x{height}x{width},'
          f'frame_b:1x3x{height}x{width}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
