"""DRBA（作画节奏保护）的资产与参数——全项目唯一一处说"它在哪、齐不齐"。

DRBA 的运行代码在引擎里（CUDA 核 `drm_timestep/drm_scale/drm_offset` + 光流引擎），
本模块只负责三件事：

1. 资产路径：`DRBA/drba_kernel.cubin` 与 `cache/zero_copy/drba_flow.engine`
2. 可用性：缺文件时给出**人能看懂**的原因（界面直接显示这句话）
3. 命令行参数：`--drba --drba-strength X`

引擎里的默认路径与本模块保持一致（都以仓库根为基准），
`tests/test_drba.py` 会断言这一点，避免两处漂移。
"""

from __future__ import annotations

from pathlib import Path

from .. import config

__all__ = ['KERNEL', 'FLOW_ENGINE', 'STRENGTH_RANGE', 'assets', 'status',
           'available', 'command_args']

# 引擎侧同名常量的基准是 `engine/` 的上两级，即仓库根
KERNEL = config.PROJECT / 'DRBA' / 'drba_kernel.cubin'
FLOW_ENGINE = config.PROJECT / 'cache' / 'zero_copy' / 'drba_flow.engine'

STRENGTH_RANGE = (0.0, 1.5)      # 0% 等同关闭；超过 1.5 偏移过大，没有意义


def assets() -> dict[str, Path]:
    """DRBA 依赖的两个文件。"""
    return {'kernel': KERNEL, 'flow_engine': FLOW_ENGINE}


def status() -> str:
    """给界面用的一句话：就绪，或指出缺了哪个。"""
    missing = [name for name, path in assets().items() if not path.is_file()]
    if not missing:
        return f'DRBA 就绪（{KERNEL.name} + {FLOW_ENGINE.name}）'
    labels = {'kernel': '逐像素 timestep 核（drba_kernel.cubin）',
              'flow_engine': '光流引擎（drba_flow.engine）'}
    return 'DRBA 不可用：缺少 ' + '、'.join(labels[name] for name in missing)


def available() -> bool:
    return all(path.is_file() for path in assets().values())


def command_args(strength: float, *, kernel: Path | None = None,
                 flow_engine: Path | None = None) -> list[str]:
    """强度 > 0 才加参数；0 视为关闭（与界面滑块一致）。

    两个路径显式传给引擎，资产因此可以搬到任意位置而不用改代码。
    """
    value = max(STRENGTH_RANGE[0], float(strength))
    if value <= 0:
        return []
    args = ['--drba', '--drba-strength', f'{value:.2f}']
    args += ['--drba-kernel', str(kernel or KERNEL)]
    args += ['--drba-engine', str(flow_engine or FLOW_ENGINE)]
    return args
