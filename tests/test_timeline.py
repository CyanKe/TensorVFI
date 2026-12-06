"""时间轴代数的不变量。

这些用例的意义：只要它们全绿，就说明「界面数字」「面板预估」「成片帧数」
用的是同一套公式——这是本次重构唯一必须守住的东西。
"""

from __future__ import annotations

import unittest

from tensorrife.domain import timeline


class SlotTest(unittest.TestCase):
    def test_first_slot_is_zero(self) -> None:
        for ratio in (1.0, 2.0, 2.5, 3.0):
            self.assertEqual(timeline.slot(0, ratio), 0)

    def test_monotonic(self) -> None:
        for ratio in (1.0, 2.0, 2.5, 3.0):
            previous = -1
            for index in range(0, 400, 7):
                value = timeline.slot(index, ratio)
                self.assertGreaterEqual(value, previous)
                previous = value

    def test_matches_legacy_expression(self) -> None:
        """和原来三处写的 ``int(round(index * ratio))`` 完全一致。"""
        for ratio in (1.0, 1.25, 2.0, 2.5, 3.0, 4.0):
            for index in range(0, 500):
                self.assertEqual(timeline.slot(index, ratio),
                                 int(round(index * ratio)))


class OutputFramesTest(unittest.TestCase):
    def test_ratio_one_keeps_frame_count(self) -> None:
        self.assertEqual(timeline.output_frames(900, 1.0), 900)

    def test_ratio_two_loses_one_slot(self) -> None:
        # 24fps→48fps：360 帧源 → 719 帧（不是名义的 720）
        self.assertEqual(timeline.output_frames(360, 2.0), 719)
        self.assertEqual(timeline.nominal_frames(360, 2.0), 720)

    def test_ratio_two_and_half(self) -> None:
        # 24fps→60fps：360 → 899
        self.assertEqual(timeline.output_frames(360, 2.5), 899)

    def test_empty_source(self) -> None:
        self.assertEqual(timeline.output_frames(0, 2.0), 0)

    def test_last_frame_always_kept(self) -> None:
        """末帧必留 ⇒ 总帧数恰好是它的槽位 +1。"""
        for ratio in (1.0, 2.0, 2.5):
            frames = 137
            self.assertEqual(timeline.output_frames(frames, ratio),
                             timeline.slot(frames - 1, ratio) + 1)


class InsertCountTest(unittest.TestCase):
    def test_adjacent_keeps_need_no_insert(self) -> None:
        self.assertEqual(timeline.insert_count(10, 11, 1.0), 0)

    def test_one_dropped_frame(self) -> None:
        self.assertEqual(timeline.insert_count(10, 12, 1.0), 1)

    def test_never_negative(self) -> None:
        self.assertEqual(timeline.insert_count(10, 10, 1.0), 0)

    def test_sum_matches_output_frames(self) -> None:
        """所有插入数 + 保留帧数 == 输出帧数（整条时间轴没有空洞）。"""
        for ratio in (1.0, 2.0, 2.5):
            source_frames = 120
            keeps = [0, 3, 7, 8, 20, 55, source_frames - 1]
            inserts = sum(timeline.insert_count(keeps[i], keeps[i + 1], ratio)
                          for i in range(len(keeps) - 1))
            self.assertEqual(inserts + len(keeps),
                             timeline.output_frames(source_frames, ratio)
                             - timeline.slot(0, ratio))


class TimestepTest(unittest.TestCase):
    def test_single_insert_is_half(self) -> None:
        self.assertEqual(timeline.alpha_table(1), [0.5])

    def test_three_inserts_are_quarters(self) -> None:
        self.assertEqual(timeline.alpha_table(3), [0.25, 0.5, 0.75])

    def test_always_inside_open_interval(self) -> None:
        for h in range(1, 9):
            for alpha in timeline.alpha_table(h):
                self.assertGreater(alpha, 0.0)
                self.assertLess(alpha, 1.0)

    def test_symmetric(self) -> None:
        table = timeline.alpha_table(5)
        for i in range(len(table)):
            self.assertAlmostEqual(table[i], 1.0 - table[-1 - i])


if __name__ == '__main__':
    unittest.main()
