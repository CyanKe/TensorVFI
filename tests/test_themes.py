"""皮肤系统测试：5 套皮肤（Studio/Claude/NVIDIA/Linear/Ink）的 QSS、资源路径与热切换。"""
from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path

from PySide6.QtWidgets import QApplication

from tensorrife import config, theme


class ThemeDefinitionTest(unittest.TestCase):
    def tearDown(self) -> None:
        theme.activate(theme.DEFAULT_THEME)

    def test_all_five_themes_registered_and_assets_exist(self) -> None:
        expected = ('studio', 'claude', 'nvidia', 'linear', 'ink')
        self.assertEqual(tuple(theme.THEME_NAMES.keys()), expected)
        for key in expected:
            self.assertIn(key, theme.THEMES)
            qss = theme.activate(key)
            self.assertTrue(qss.strip())
            self.assertEqual(theme.current(), key)
            urls = re.findall(r'url\(([^)]+)\)', qss)
            self.assertGreater(len(urls), 0, f'{key} 缺少箭头/勾选资源')
            for raw in urls:
                path = Path(raw.strip('\'"'))
                self.assertTrue(path.is_file(), f'{key} 引用的资源不存在: {path}')

    def test_claude_theme_tokens_and_qss(self) -> None:
        qss = theme.activate('claude')
        self.assertTrue(theme.C['is_light'])
        self.assertEqual(theme.C['bg'], '#FAF9F5')
        self.assertEqual(theme.C['accent'], '#CC785C')
        self.assertEqual(theme.C['log_bg'], '#181715')
        self.assertIn('arrow-up-dark.png', qss)
        self.assertIn('arrow-down-dark.png', qss)
        self.assertIn('check-light.png', qss)
        self.assertIn('Georgia', qss)
        self.assertIn('font-weight: 400', qss)
        self.assertIn('QPushButton#Primary:disabled { background: #E6DFD8;', qss)

    def test_nvidia_theme_tokens_and_qss(self) -> None:
        qss = theme.activate('nvidia')
        self.assertFalse(theme.C['is_light'])
        self.assertEqual(theme.C['bg'], '#000000')
        self.assertEqual(theme.C['accent'], '#76B900')
        self.assertEqual(theme.C['radius_btn'], '2px')
        self.assertEqual(theme.C['card_radius'], '2px')
        self.assertIn('check-dark.png', qss)
        self.assertIn('arrow-up.png', qss)
        self.assertIn('arrow-down.png', qss)
        self.assertIn('border-left: 3px solid #76B900', qss)
        self.assertNotIn('qlineargradient', qss)


class ThemeWindowSwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self._saved_paths = (
            config.CONFIG_PATH,
            config.OUTPUT_DIR,
            config.ANALYSIS_CACHE_DIR,
        )
        config.CONFIG_PATH = root / 'config.json'
        config.OUTPUT_DIR = root / 'outputs'
        config.ANALYSIS_CACHE_DIR = root / 'analysis_cache'
        theme.activate(theme.DEFAULT_THEME)

    def tearDown(self) -> None:
        config.CONFIG_PATH, config.OUTPUT_DIR, config.ANALYSIS_CACHE_DIR = self._saved_paths
        theme.activate(theme.DEFAULT_THEME)
        self._tmp.cleanup()

    def test_switch_all_skins_on_main_window(self) -> None:
        from tensorrife.ui.main_window import MainWindow

        win = MainWindow()
        try:
            for key, label in theme.THEME_NAMES.items():
                win._set_skin(key)
                self.assertEqual(theme.current(), key)
                self.assertEqual(win.cfg['theme'], key)
                self.assertEqual(win.skin_btn.text(), label)
                if key == 'nvidia':
                    self.assertEqual(win.spinner._color.name().lower(), '#bff230')
                elif key == 'claude':
                    self.assertEqual(win.spinner._color.name().lower(), '#2e7d45')
        finally:
            win.close()


if __name__ == '__main__':
    unittest.main()
