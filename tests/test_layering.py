"""目录规则的可执行版本。

守三条：
1. `tensorrife/domain/`（含子包）只能 import 标准库 —— 领域逻辑必须能脱离 GPU/ffmpeg/Qt 单测；
2. `tensorrife/adapters/` 不许 import Qt —— 适配器要能被 CLI / 测试 / 脚本直接复用；
3. 领域模块 import 时不做 I/O（不读文件、不起进程）。

规则写在 `docs/architecture.md` 第 2 节。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / 'tensorrife'
DOMAIN = APP / 'domain'
ADAPTERS = APP / 'adapters'
STDLIB = set(sys.stdlib_module_names)


def _resolve_relative(path: Path, level: int, module: str | None) -> str:
    """把 `from ..gap import Gap` 解析成 `tensorrife.domain.gap` 这样的绝对名字。"""
    parts = list(path.parent.relative_to(APP).parts)
    if level > 1:
        parts = parts[:-(level - 1)] if level - 1 <= len(parts) else []
    return '.'.join(['tensorrife'] + parts + ([module] if module else []))


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                names.add(_resolve_relative(path, node.level, node.module))
            elif node.module:
                names.add(node.module.split('.')[0])
    return names


def python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob('*.py') if p.name != '__init__.py')


class DomainPurityTest(unittest.TestCase):
    def test_domain_files_exist(self) -> None:
        names = {p.name for p in DOMAIN.rglob('*.py')}
        self.assertIn('timeline.py', names)
        self.assertIn('gap.py', names)
        self.assertIn('policy', {p.name for p in DOMAIN.iterdir()})

    def test_domain_imports_stdlib_only(self) -> None:
        for path in python_files(DOMAIN):
            with self.subTest(module=str(path.relative_to(APP))):
                used = imported_modules(path)
                # 包内引用（app.domain.*）合法；标准库合法；其余一律算外部依赖
                external = sorted(name for name in used
                                  if name not in STDLIB
                                  and name != '__future__'
                                  and not name.startswith('tensorrife.domain'))
                self.assertEqual(
                    external, [],
                    f'{path.name} 引入了非标准库依赖：{external}。'
                    '领域逻辑要能脱离 GPU / ffmpeg / Qt 单独测试，'
                    '这类依赖请放到 adapters/ 层。')

    def test_domain_does_no_io_at_import(self) -> None:
        for path in python_files(DOMAIN):
            source = path.read_text(encoding='utf-8')
            for banned in ('subprocess', 'open(', 'requests'):
                self.assertNotIn(banned, source,
                                 f'{path.name} 里出现了 {banned}，领域层不做 I/O')


class AdapterPurityTest(unittest.TestCase):
    def test_adapters_do_not_import_qt(self) -> None:
        for path in python_files(ADAPTERS):
            with self.subTest(module=path.name):
                used = imported_modules(path)
                self.assertNotIn('PySide6', used, '适配器不许依赖 Qt')
                self.assertNotIn('pyqtgraph', used, '适配器不许依赖 pyqtgraph')


if __name__ == '__main__':
    unittest.main()
