"""出站适配器：所有"跟外界打交道"的代码都放这里（ffmpeg / 引擎 / 配置 / GPU）。

规则（`docs/architecture.md` 第 2 节）：
本包**不允许 import PySide6 / pyqtgraph**——界面在 `app/ui/`，
适配器要能被 CLI、测试、脚本直接复用。
"""
