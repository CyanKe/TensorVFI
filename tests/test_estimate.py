"""耗时预估的回归测试。

这张表锁的是"预期量级"：改了标定数据要一起改测试，改坏了立刻红。
"""

from __future__ import annotations

import unittest

from tensorrife.application import estimate

FULL_HD = (1920, 1080)
QHD = (2560, 1440)


class ScaleTest(unittest.TestCase):
    def test_1080p_hits_measured_value(self) -> None:
        """1080p 下 4.22_lite 的全动态拆分 FP16 单价应落在实测的 7.07 ms 附近。"""
        stats = {'keep': 0, 'insert': 100}
        seconds = estimate.estimate_seconds(stats, *FULL_HD, '4.22_lite')
        per_frame = (seconds - estimate.STARTUP_SECONDS) / 100 * 1000
        self.assertAlmostEqual(per_frame, 7.07, delta=0.05)

    def test_1440p_hits_measured_value(self) -> None:
        stats = {'keep': 0, 'insert': 100}
        seconds = estimate.estimate_seconds(stats, *QHD, '4.22_lite')
        per_frame = (seconds - estimate.STARTUP_SECONDS) / 100 * 1000
        self.assertAlmostEqual(per_frame, 13.01, delta=0.05)

    def test_4k_auto_scale_faster_than_full_scale(self) -> None:
        stats = {'keep': 0, 'insert': 100}
        t_auto = estimate.estimate_seconds(stats, 3840, 2160, '4.22_lite', rife_scale='auto')
        t_full = estimate.estimate_seconds(stats, 3840, 2160, '4.22_lite', rife_scale='1.0')
        self.assertLess(t_auto, t_full)

    def test_scaling_is_monotonic(self) -> None:
        stats = {'keep': 10, 'insert': 90}
        small = estimate.estimate_seconds(stats, 1280, 720)
        big = estimate.estimate_seconds(stats, 3840, 2160)
        self.assertLess(small, big)


class ModelOrderTest(unittest.TestCase):
    def test_heavy_slower_than_lite(self) -> None:
        stats = {'keep': 100, 'insert': 100}
        values = [estimate.estimate_seconds(stats, *FULL_HD, model)
                  for model in ('4.17_lite', '4.22_lite', '4.26_heavy')]
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])

    def test_unknown_model_falls_back(self) -> None:
        stats = {'keep': 10, 'insert': 10}
        fallback = estimate.estimate_seconds(stats, *FULL_HD,
                                             estimate.DEFAULT_MODEL)
        self.assertEqual(
            estimate.estimate_seconds(stats, *FULL_HD, '4.25'),  # 已下架的模型
            fallback)


class DrbaTest(unittest.TestCase):
    def test_drba_adds_flow_cost_per_interpolated_frame(self) -> None:
        stats = {'keep': 0, 'insert': 100}
        plain = estimate.estimate_seconds(stats, *FULL_HD, '4.22_lite')
        with_drba = estimate.estimate_seconds(stats, *FULL_HD, '4.22_lite',
                                              drba=True)
        delta_ms = (with_drba - plain) * 1000 / 100
        self.assertAlmostEqual(delta_ms, 3.56, delta=0.05)

    def test_drba_costs_nothing_without_interpolated_frames(self) -> None:
        stats = {'keep': 100, 'insert': 0}
        plain = estimate.estimate_seconds(stats, *FULL_HD, '4.22_lite')
        with_drba = estimate.estimate_seconds(stats, *FULL_HD, '4.22_lite',
                                              drba=True)
        self.assertAlmostEqual(plain, with_drba)


class CompositionTest(unittest.TestCase):
    def test_empty_job_is_startup_only(self) -> None:
        self.assertAlmostEqual(
            estimate.estimate_seconds({'keep': 0, 'insert': 0}, *FULL_HD),
            estimate.STARTUP_SECONDS)

    def test_original_frames_are_cheaper_than_interpolated(self) -> None:
        one_keep = estimate.estimate_seconds({'keep': 1, 'insert': 0}, *FULL_HD)
        one_insert = estimate.estimate_seconds({'keep': 0, 'insert': 1}, *FULL_HD)
        self.assertLess(one_keep, one_insert)

    def test_more_holds_mean_longer_total(self) -> None:
        """去重模式：判定重复越多 → 插值帧越多 → 总时间越长。"""
        few = estimate.estimate_seconds({'keep': 900, 'insert': 100}, *FULL_HD)
        many = estimate.estimate_seconds({'keep': 500, 'insert': 500}, *FULL_HD)
        self.assertLess(few, many)

    def test_explain_mentions_model_and_drba(self) -> None:
        text = estimate.explain({'keep': 10, 'insert': 90}, *FULL_HD,
                                '4.26_heavy', drba=True)
        self.assertIn('4.26_heavy', text)
        self.assertIn('DRBA', text)


if __name__ == '__main__':
    unittest.main()
