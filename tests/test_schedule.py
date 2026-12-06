"""判定规则的回归测试：一旦改动 `build()` 的逻辑，这里会先报警。

覆盖的是文档《重复帧判定流程》里写死的三条性质：
  1. 保持段的判定不吃 dup_thr 的绝对值（自适应只看相对运动 + 上限兜底）
  2. 色度闸门能挡住"等亮度换色"
  3. 调度表的帧数守恒：保留帧 + 插入帧 == 输出帧数，且末行 InsertAfter 为 0
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from tensorrife import schedule_build as sb
from tests import fixtures


def build(diffs, chroma=None, *, fps=60.0, out_fps=60.0,
          dup=0.5, scene=20.0, adaptive=True):
    return sb.build(diffs, fps=fps, out_fps=out_fps, dup_thr=dup,
                    scene_thr=scene, adaptive=adaptive, chroma=chroma)


class DetectionTest(unittest.TestCase):
    def test_on_twos_detected(self) -> None:
        diffs, chroma = fixtures.on_twos(groups=20, gap=8.0)
        sched = build(diffs, chroma)
        self.assertEqual(sched.holds, 20, '一拍二应当识别出 20 个保持间隙')

    def test_cut_detected(self) -> None:
        diffs, chroma = fixtures.with_cut(cut_at=30, cut_value=40.0)
        sched = build(diffs, chroma)
        self.assertEqual(sched.cuts, 1)
        self.assertTrue(sched.cut_mask[30])
        self.assertFalse(sched.hold_mask[30], '转场间隙不能同时算重复')

    def test_letterbox_cut_detected_by_multi_feature_without_lowering_scene_thr(self) -> None:
        """21:9 加黑边导致硬切平均 Y 被压到 15.4 (<20)，靠光流断层+孤立峰+色度/局部峰识别。"""
        n = 40
        diffs = [1.2] * n
        chroma = [0.8] * n
        peak_tiles = [4.0] * n
        flow_valid = [180] * n
        # gap=18: 21:9 黑边压低硬切（Y=15.4 < 20，但孤立主峰 + 光流断层 fv=0 + 局部块/色度跳变）
        diffs[18] = 15.4
        chroma[18] = 9.5
        peak_tiles[18] = 105.0
        flow_valid[18] = 0
        # gap=28..31: 连续高速大运动连峰（Y=17.5，但连续且光流未断），绝不能误判转场
        for k in (28, 29, 30, 31):
            diffs[k] = 17.5
            chroma[k] = 6.5
            peak_tiles[k] = 95.0
            flow_valid[k] = 28

        sched = sb.build(
            diffs, fps=60.0, out_fps=60.0, dup_thr=0.5, scene_thr=20.0, adaptive=True,
            chroma=chroma, peak_tiles=peak_tiles, flow_valid=flow_valid,
        )
        self.assertEqual(sched.cuts, 1)
        self.assertTrue(sched.cut_mask[18])
        for k in (28, 29, 30, 31):
            self.assertFalse(sched.cut_mask[k])

    def test_static_run_detected(self) -> None:
        diffs, chroma = fixtures.static_run(start=10, run=6, length=40)
        sched = build(diffs, chroma)
        self.assertEqual(sched.holds, 6)
        self.assertTrue(all(sched.hold_mask[10:16]))

    def test_adaptive_ignores_absolute_dup_threshold(self) -> None:
        """文档里承诺的：自适应模式下 dup_thr 0.1 与 2.0 结果相同。"""
        diffs, chroma = fixtures.on_twos(groups=15, gap=8.0)
        low = build(diffs, chroma, dup=0.1)
        high = build(diffs, chroma, dup=2.0)
        self.assertEqual(low.hold_mask, high.hold_mask)


class ChromaGateTest(unittest.TestCase):
    def test_equal_luma_colour_jump_is_not_a_hold(self) -> None:
        diffs, chroma = fixtures.chroma_jump(at=10, length=20)
        without = build(diffs, chroma=None)
        with_gate = build(diffs, chroma=chroma)
        self.assertTrue(without.hold_mask[10], '只看亮度时它会被当成重复')
        self.assertFalse(with_gate.hold_mask[10], '加了色度闸门就不该算重复')

    def test_no_false_positive_on_plain_duplicates(self) -> None:
        """色度没有变化时，闸门不许误杀真重复帧。"""
        diffs = [0.0] * 12
        chroma = [0.0] * 12
        sched = build(diffs, chroma=chroma)
        self.assertTrue(all(sched.hold_mask))


class ScheduleIntegrityTest(unittest.TestCase):
    def test_frame_conservation(self) -> None:
        diffs, chroma = fixtures.on_twos(groups=30, gap=8.0)
        for out_fps in (60.0, 120.0):
            sched = build(diffs, chroma, out_fps=out_fps)
            inserts = sum(sched.insert.values())
            self.assertEqual(len(sched.keep) + inserts, sched.total_frames)

    def test_first_and_last_frame_kept(self) -> None:
        diffs, chroma = fixtures.static_run(length=40)
        sched = build(diffs, chroma)
        self.assertEqual(sched.keep[0], 0)
        self.assertEqual(sched.keep[-1], len(diffs))

    def test_last_row_has_no_insert(self) -> None:
        diffs, chroma = fixtures.on_twos(groups=10)
        sched = build(diffs, chroma)
        rows = sched.rows()
        self.assertEqual(rows[-1][1], 0)

    def test_csv_round_trip(self) -> None:
        diffs, chroma = fixtures.chroma_jump(length=20)
        sched = build(diffs, chroma)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'schedule.csv'
            sched.write_csv(path)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0]), ['KeepIndex', 'InsertAfter', 'Chroma', 'Static'])
        self.assertEqual(len(rows), len(sched.keep))
        self.assertEqual(sum(int(r['InsertAfter']) for r in rows), sum(sched.insert.values()))
        # 有一个间隙被色度闸门否决 → 应该有一行标记 Chroma=1
        self.assertTrue(any(r['Chroma'] == '1' for r in rows))

    def test_duration_matches_frames(self) -> None:
        diffs, chroma = fixtures.on_twos(groups=30)
        sched = build(diffs, chroma, fps=60.0, out_fps=60.0)
        self.assertAlmostEqual(sched.duration, sched.total_frames / 60.0, places=6)


if __name__ == '__main__':
    unittest.main()
