"""引擎构建耗时：解析日志、命中缓存、预测量级。

数据来自真实的 trtexec 日志格式（`Engine generation completed in X seconds`），
测试用的是合成日志，不依赖本机缓存目录。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tensorrife.adapters import engines

STATIC_LOG = """\
[11/23/2026-09:00:00] [I] === Model Options ===
[11/23/2026-09:00:00] [I] --shapes=input:1x11x1088x1920
[11/23/2026-09:00:31] [I] Engine generation completed in 31.25 seconds.
"""

DYNAMIC_LOG = """\
[11/23/2026-09:00:00] [I] --minShapes=input:1x11x192x320
[11/23/2026-09:00:00] [I] --optShapes=input:1x11x1088x1920
[11/23/2026-09:00:00] [I] --maxShapes=input:1x11x2304x4096
[11/23/2026-09:00:18] [I] Engine generation completed in 18.40 seconds.
"""


class ParseTest(unittest.TestCase):
    def test_model_name_from_static_file(self) -> None:
        self.assertEqual(engines.model_from_name('rife_4.22_lite_1920x1088.engine'),
                         '4.22_lite')

    def test_model_name_from_dynamic_file(self) -> None:
        self.assertEqual(engines.model_from_name('rife_4.22_lite_dyn.engine'),
                         '4.22_lite')

    def test_parse_static(self) -> None:
        record = engines.parse_log(STATIC_LOG, 'rife_4.22_lite_1920x1088.engine')
        self.assertIsNotNone(record)
        self.assertEqual((record.model, record.width, record.height),
                         ('4.22_lite', 1920, 1088))
        self.assertFalse(record.dynamic)
        self.assertAlmostEqual(record.seconds, 31.25)

    def test_parse_dynamic_uses_opt_shape(self) -> None:
        record = engines.parse_log(DYNAMIC_LOG, 'rife_4.22_lite_dyn.engine')
        self.assertIsNotNone(record)
        self.assertTrue(record.dynamic)
        self.assertEqual((record.width, record.height), (1920, 1088))

    def test_parse_without_time_returns_none(self) -> None:
        self.assertIsNone(engines.parse_log('nothing here', 'x.engine'))


class PredictTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / 'rife_4.22_lite_1920x1088.engine.build.log').write_text(
            STATIC_LOG, encoding='utf-8')
        (self.dir / 'rife_4.22_lite_dyn.engine.build.log').write_text(
            DYNAMIC_LOG, encoding='utf-8')

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_records_scans_logs(self) -> None:
        found = engines.records(self.dir)
        self.assertEqual(len(found), 2)

    def test_wall_time_file_wins_over_log(self) -> None:
        """同时存在 *.build.time 与 *.build.log 时，用实际耗时。"""
        import json
        (self.dir / 'rife_4.22_lite_1920x1088.engine.build.time').write_text(
            json.dumps({'model': '4.22_lite', 'width': 1920, 'height': 1088,
                        'dynamic': False, 'wall_seconds': 54.3}), encoding='utf-8')
        pred = engines.predict('4.22_lite', 1920, 1088, directory=self.dir)
        self.assertTrue(pred.confident)
        self.assertAlmostEqual(pred.seconds, 54.3)
        self.assertIn('实际耗时', pred.detail)

    def test_log_only_marks_self_reported(self) -> None:
        pred = engines.predict('4.22_lite', 1920, 1088, directory=self.dir)
        self.assertIn('trtexec 自报', pred.detail)

    def test_engine_present_means_zero(self) -> None:
        (self.dir / 'rife_4.22_lite_1920x1088.engine').write_bytes(b'x' * 4096)
        pred = engines.predict('4.22_lite', 1920, 1088, directory=self.dir)
        self.assertTrue(pred.confident)
        self.assertEqual(pred.seconds, 0.0)

    def test_exact_shape_uses_measured_value(self) -> None:
        pred = engines.predict('4.22_lite', 1920, 1088, directory=self.dir)
        self.assertTrue(pred.confident)
        self.assertAlmostEqual(pred.seconds, 31.25)

    def test_unknown_shape_gives_no_number(self) -> None:
        """没有同形状实测就不给数（不内插、不外推）。"""
        pred = engines.predict('4.22_lite', 2560, 1440, directory=self.dir)
        self.assertIsNone(pred.seconds)
        self.assertFalse(pred.confident)
        self.assertIn('耗时未知', pred.detail)

    def test_history_is_listed_as_fact_only(self) -> None:
        pred = engines.predict('4.22_lite', 2560, 1440, directory=self.dir)
        self.assertIn('历史实测', pred.detail)
        self.assertIn('不做外推', pred.detail)

    def test_unknown_model_gives_no_number(self) -> None:
        pred = engines.predict('9.99_unknown', 1280, 720, directory=self.dir)
        self.assertIsNone(pred.seconds)
        self.assertIn('还没有任何构建记录', pred.detail)

    def test_empty_dir_gives_no_number(self) -> None:
        empty = self.dir / 'empty'
        empty.mkdir()
        pred = engines.predict('4.22_lite', 1920, 1088, directory=empty)
        self.assertIsNone(pred.seconds)
        self.assertFalse(pred.confident)


if __name__ == '__main__':
    unittest.main()
