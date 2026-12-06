"""应用层：与界面无关的用例。

规则（`docs/architecture.md`）：这里可以 import `domain` 和 `adapters` 的**协议/数据**，
但**不许 import PySide6**——用例要能被 CLI、脚本、测试直接调用。
"""
