"""渲染计划（`plan_render`）的黄金用例。

这一层锁的是「点开始补帧 → 引擎收到什么」。历史上最贵的那个 bug
（`schedule_path` 被提前清空，镜头自适应从未生效）在这里会直接红。
"""

from __future__ import annotations

import unittest
from pathlib import Path

from tensorrife.application import render

SRC = Path('D:/video/in.mp4')
OUT = Path('D:/video/out.mp4')
TABLE = Path('D:/video/in.schedule.csv')


def options(**overrides) -> render.RenderOptions:
    base = dict(mode='auto', source=SRC, output=OUT, model='4.22_lite',
                cq=25, dup_thr=0.5, scene_thr=20.0, source_fps=60.0)
    base.update(overrides)
    return render.RenderOptions(**base)


def flags(args: list[str]) -> set[str]:
    return {item for item in args if item.startswith('--')}


def value_of(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args else None


class ScheduleReuseTest(unittest.TestCase):
    def test_fresh_schedule_is_used(self) -> None:
        """回归锁：有新鲜的表就必须用表，不许退回 --auto-schedule。"""
        plan = render.plan_render(options(schedule=TABLE, schedule_valid=True))
        self.assertIn('--schedule', plan.args)
        self.assertNotIn('--auto-schedule', plan.args)
        self.assertTrue(plan.used_schedule)
        self.assertEqual(plan.warnings, [])

    def test_stale_schedule_falls_back_with_warning(self) -> None:
        plan = render.plan_render(options(schedule=TABLE, schedule_valid=False))
        self.assertNotIn('--schedule', plan.args)
        self.assertIn('--auto-schedule', plan.args)
        self.assertEqual(plan.warnings, [render.NO_SCHEDULE_WARNING])

    def test_no_schedule_at_all_warns(self) -> None:
        plan = render.plan_render(options())
        self.assertIn('--auto-schedule', plan.args)
        self.assertFalse(plan.used_schedule)
        self.assertTrue(plan.warnings)


class ModeTest(unittest.TestCase):
    def test_auto_mode_keeps_source_rate(self) -> None:
        plan = render.plan_render(options(mode='auto'))
        self.assertNotIn('--target-fps', plan.args)
        self.assertIn('--auto-schedule', plan.args)

    def test_target_mode_sets_fps(self) -> None:
        plan = render.plan_render(options(mode='target', target_fps=48.0,
                                          source_fps=24.0))
        self.assertEqual(value_of(plan.args, '--target-fps'), '48')
        self.assertIn('--auto-schedule', plan.args)
        self.assertEqual(plan.effective_target_fps, 48.0)

    def test_classic_mode_multiplier(self) -> None:
        plan = render.plan_render(options(mode='classic', target_fps=72.0,
                                          source_fps=24.0, multiplier=3))
        self.assertEqual(value_of(plan.args, '--target-fps'), '72')
        self.assertIn('--scene-detect', plan.args)
        self.assertNotIn('--auto-schedule', plan.args, '经典模式不丢帧')

    def test_target_below_source_is_rejected(self) -> None:
        plan = render.plan_render(options(mode='target', target_fps=12.0,
                                          source_fps=24.0))
        self.assertIsNotNone(plan.error)
        self.assertEqual(plan.error.title, '目标帧率不合法')

    def test_csv_mode_uses_existing_file(self) -> None:
        plan = render.plan_render(options(mode='csv', csv_target=TABLE,
                                          csv_exists=True))
        self.assertEqual(value_of(plan.args, '--schedule'), str(TABLE))
        self.assertIn('使用已有的调度表', plan.notes[0])

    def test_csv_mode_reports_generation(self) -> None:
        plan = render.plan_render(options(mode='csv', csv_target=TABLE,
                                          csv_exists=False))
        self.assertIn('已按当前规则生成', plan.notes[0])

    def test_csv_mode_without_target_is_rejected(self) -> None:
        plan = render.plan_render(options(mode='csv', csv_target=None))
        self.assertIsNotNone(plan.error)
        self.assertEqual(plan.error.title, '需要调度表')

    def test_classic_with_schedule_uses_it(self) -> None:
        plan = render.plan_render(options(mode='classic', target_fps=48.0,
                                          source_fps=24.0, schedule=TABLE,
                                          schedule_valid=True))
        self.assertEqual(value_of(plan.args, '--schedule'), str(TABLE))
        self.assertEqual(value_of(plan.args, '--target-fps'), '48')


class SwitchTest(unittest.TestCase):
    def test_rife_scale_flag_emitted(self) -> None:
        plan = render.plan_render(options(rife_scale='0.5'))
        self.assertEqual(value_of(plan.args, '--rife-scale'), '0.5')
        plan_auto = render.plan_render(options())
        self.assertEqual(value_of(plan_auto.args, '--rife-scale'), 'auto')

    def test_skip_static_only_when_positive(self) -> None:
        self.assertNotIn('--skip-static', render.plan_render(options()).args)
        plan = render.plan_render(options(skip_static=1.0))
        self.assertEqual(value_of(plan.args, '--skip-static'), '1')

    def test_drba_flags_and_conflict_note(self) -> None:
        plan = render.plan_render(options(mode='auto', drba=True,
                                          drba_strength=0.7))
        self.assertIn('--drba', plan.args)
        self.assertEqual(value_of(plan.args, '--drba-strength'), '0.70')
        self.assertIn(render.DRBA_CONFLICT, plan.notes)

    def test_drba_in_classic_has_no_conflict_note(self) -> None:
        plan = render.plan_render(options(mode='classic', target_fps=48.0,
                                          source_fps=24.0, drba=True,
                                          drba_strength=1.0))
        self.assertNotIn(render.DRBA_CONFLICT, plan.notes)

    def test_thresholds_always_present_outside_csv(self) -> None:
        for mode in ('auto', 'classic'):
            with self.subTest(mode=mode):
                args = render.plan_render(
                    options(mode=mode, target_fps=48.0, source_fps=24.0)).args
                self.assertIn('--dup-threshold', args)
                self.assertIn('--scene-threshold', args)

    def test_command_prepends_python(self) -> None:
        plan = render.plan_render(options())
        self.assertEqual(plan.command('py.exe')[0], 'py.exe')


if __name__ == '__main__':
    unittest.main()
