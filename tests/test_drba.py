"""DRBA 接线的回归测试。

守三件事：
1. 参数拼装（强度 0 = 关闭）
2. 资产缺失时给出可读原因，而不是让引擎在启动后才崩
3. `plan_render` 在不可用时拒绝运行（带原因的 PlanError）
"""

from __future__ import annotations

import unittest
from pathlib import Path

from tensorrife.adapters import drba
from tensorrife.application import render

SRC = Path('D:/video/in.mp4')
OUT = Path('D:/video/out.mp4')


def options(**overrides) -> render.RenderOptions:
    base = dict(mode='auto', source=SRC, output=OUT, model='4.22_lite',
                cq=25, dup_thr=0.5, scene_thr=20.0, source_fps=60.0)
    base.update(overrides)
    return render.RenderOptions(**base)


class CommandArgsTest(unittest.TestCase):
    def test_off_is_empty(self) -> None:
        self.assertEqual(drba.command_args(0.0), [])

    def test_strength_keeps_two_decimals(self) -> None:
        args = drba.command_args(1.0)
        self.assertEqual(args[:3], ['--drba', '--drba-strength', '1.00'])
        self.assertEqual(drba.command_args(0.7)[2], '0.70')

    def test_asset_paths_are_passed_explicitly(self) -> None:
        """资产可以搬到任意位置：路径必须由调用方传下去，而不是藏在引擎里。"""
        args = drba.command_args(1.0)
        self.assertEqual(args[args.index('--drba-kernel') + 1], str(drba.KERNEL))
        self.assertEqual(args[args.index('--drba-engine') + 1],
                         str(drba.FLOW_ENGINE))

    def test_custom_paths_win(self) -> None:
        custom = (drba.command_args(1.0, kernel=Path('D:/alt/k.cubin'),
                                    flow_engine=Path('D:/alt/f.engine')))
        self.assertEqual(custom[custom.index('--drba-kernel') + 1], 'D:\\alt\\k.cubin'
                         if False else str(Path('D:/alt/k.cubin')))

    def test_negative_treated_as_off(self) -> None:
        self.assertEqual(drba.command_args(-1.0), [])


class AssetsTest(unittest.TestCase):
    def test_paths_are_project_relative(self) -> None:
        self.assertEqual(drba.KERNEL.name, 'drba_kernel.cubin')
        self.assertEqual(drba.FLOW_ENGINE.name, 'drba_flow.engine')

    def test_engine_default_paths_agree(self) -> None:
        """引擎里的默认路径必须和这里指向同一个位置（两处不许漂移）。"""
        engine = Path('engine/interp.py').resolve()
        if not engine.is_file():
            self.skipTest('不在仓库根运行')
        text = engine.read_text(encoding='utf-8')
        self.assertIn("'DRBA' / 'drba_kernel.cubin'", text)
        self.assertIn("'drba_flow.engine'", text)

    def test_status_mentions_missing_file(self) -> None:
        real = drba.assets
        try:
            drba.KERNEL = Path('D:/__nope__/drba_kernel.cubin')   # type: ignore[assignment]
            text = drba.status()
        finally:
            del drba.KERNEL
            import importlib
            importlib.reload(drba)                                  # 恢复常量
        self.assertIn('不可用', text)
        self.assertIn('drba_kernel.cubin', text)


class PlanTest(unittest.TestCase):
    def test_available_passes_flags(self) -> None:
        plan = render.plan_render(options(drba=True, drba_strength=1.0,
                                          drba_available=True))
        self.assertIn('--drba', plan.args)
        self.assertEqual(plan.args[plan.args.index('--drba-strength') + 1], '1.00')

    def test_unavailable_is_rejected_with_reason(self) -> None:
        plan = render.plan_render(options(
            drba=True, drba_strength=1.0, drba_available=False,
            drba_reason='DRBA 不可用：缺少 光流引擎（drba_flow.engine）'))
        self.assertIsNotNone(plan.error)
        self.assertEqual(plan.error.title, 'DRBA 不可用')
        self.assertIn('drba_flow.engine', plan.error.message)

    def test_off_does_not_require_assets(self) -> None:
        plan = render.plan_render(options(drba=False, drba_available=False))
        self.assertIsNone(plan.error)
        self.assertNotIn('--drba', plan.args)


if __name__ == '__main__':
    unittest.main()
