"""配置清洗的回归测试：脏 config.json 不能把程序带偏。

历史上踩过的坑：
* 下架模型（4.25 / IFRNet）留在文件里
* 旧键 ``adaptive`` 存成 None，被当成 False 读
* 阈值/倍率越界（dup=0.02 这种）
"""

from __future__ import annotations

import unittest

from tensorrife import config


class SanitizeTest(unittest.TestCase):
    def test_retired_model_falls_back(self) -> None:
        for stale in ('4.25', 'ifrnet', '', None, '4.25_lite'):
            with self.subTest(model=stale):
                clean = config.sanitize({'model': stale})
                self.assertEqual(clean['model'], config.DEFAULTS['model'])

    def test_known_model_is_kept(self) -> None:
        clean = config.sanitize({'model': '4.26_heavy'})
        self.assertEqual(clean['model'], '4.26_heavy')

    def test_numbers_are_clamped(self) -> None:
        clean = config.sanitize({'dup_threshold': -5, 'scene_threshold': 9999,
                                 'mult': 0, 'cq': 99, 'drba_strength': 9})
        self.assertEqual(clean['dup_threshold'], 0.0)
        self.assertEqual(clean['scene_threshold'], 255.0)
        self.assertEqual(clean['mult'], 1)
        self.assertEqual(clean['cq'], 51)
        self.assertEqual(clean['drba_strength'], 1.5)

    def test_bad_numbers_fall_back_to_defaults(self) -> None:
        clean = config.sanitize({'dup_threshold': 'abc', 'mult': None})
        self.assertEqual(clean['dup_threshold'], config.DEFAULTS['dup_threshold'])
        self.assertEqual(clean['mult'], config.DEFAULTS['mult'])

    def test_legacy_adaptive_key_is_dropped(self) -> None:
        clean = config.sanitize({'adaptive': None})
        self.assertNotIn('adaptive', clean)
        self.assertIn('dup_adaptive', clean)
        self.assertTrue(clean['dup_adaptive'])

    def test_none_booleans_become_real_bools(self) -> None:
        clean = config.sanitize({'dup_adaptive': None, 'skip_static_on': None,
                                 'drba': None})
        for key in ('dup_adaptive', 'skip_static_on', 'drba'):
            self.assertIsInstance(clean[key], bool)

    def test_unknown_mode_falls_back(self) -> None:
        self.assertEqual(config.sanitize({'mode': 'weird'})['mode'], 'classic')
        self.assertEqual(config.sanitize({'engine_mode': 'fast'})['engine_mode'],
                         'dynamic')

    def test_private_keys_are_not_persisted(self) -> None:
        clean = config.sanitize({'_proc': object(), 'cq': 30})
        self.assertNotIn('_proc', clean)
        self.assertEqual(clean['cq'], 30)

    def test_advanced_detection_keys_sanitized(self) -> None:
        clean = config.sanitize({
            'local_peak_thr': -3.0,
            'fade_drift_thr': 99.0,
            'cadence_ratio': 0.5,
            'static_min_run': 120,
            'static_protect': None,
        })
        self.assertEqual(clean['local_peak_thr'], 0.0)
        self.assertEqual(clean['fade_drift_thr'], 12.0)
        self.assertEqual(clean['cadence_ratio'], 1.2)
        self.assertEqual(clean['static_min_run'], 60)
        self.assertIs(clean['static_protect'], False)


if __name__ == '__main__':
    unittest.main()
