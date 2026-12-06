"""给 onnx2torch 补上缺失的算子（RIFE 的 ONNX 用到 GridSample，官方没实现）。

`import onnx_ext` 之后 `onnx2torch.convert()` 就能处理 GridSample v16。

## 语义对照

ONNX GridSample v16 与 `torch.nn.functional.grid_sample` 的约定本来就一致：

* grid 形状 `(N, H_out, W_out, 2)`，最后一维是 `(x, y)`
* 坐标归一化到 `[-1, 1]`
* `mode`: 0=bilinear / 1=nearest / 2=bicubic
* `padding_mode`: 0=zeros / 1=border / 2=reflection
* `align_corners`: 默认 0（=False）

所以转换就是属性改名 + 转调。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from onnx2torch.node_converters.registry import add_converter
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OnnxToTorchModule
from onnx2torch.utils.common import OperationConverterResult
from onnx2torch.utils.common import onnx_mapping_from_node

# opset 16 里 mode / padding_mode 是字符串，老一点的是整数，两种都要认
_MODES = {0: 'bilinear', 1: 'nearest', 2: 'bicubic',
          'linear': 'bilinear', 'bilinear': 'bilinear',
          'nearest': 'nearest', 'cubic': 'bicubic', 'bicubic': 'bicubic'}
_PADDING = {0: 'zeros', 1: 'border', 2: 'reflection',
            'zeros': 'zeros', 'border': 'border', 'reflection': 'reflection'}


def _pick(table: dict, raw):
    if isinstance(raw, str):
        try:
            raw = int(raw)
        except ValueError:
            return table[raw]
    return table[raw]


class OnnxGridSample(nn.Module, OnnxToTorchModule):
    def __init__(self, mode: str, padding_mode: str, align_corners: bool) -> None:
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, input_tensor: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return F.grid_sample(
            input_tensor, grid,
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=self.align_corners,
        )


@add_converter(operation_type='GridSample', version=16)
def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # noqa: ARG001
    mode = _pick(_MODES, node.attributes.get('mode', 0))
    padding = _pick(_PADDING, node.attributes.get('padding_mode', 0))
    align = node.attributes.get('align_corners', 0)
    align = bool(int(align)) if not isinstance(align, bool) else align
    return OperationConverterResult(
        torch_module=OnnxGridSample(mode, padding, align),
        onnx_mapping=onnx_mapping_from_node(node=node),
    )
