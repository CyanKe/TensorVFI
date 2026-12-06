"""Studio、Claude、NVIDIA、Linear 和 Ink 的界面与曲线配色。

运行时只改同一份 C。其它模块 from .theme import C 拿到的是这个 dict，
activate() 就地更新，所以切换皮肤不必重新 import。
"""
from __future__ import annotations

from pathlib import Path

FONT_UI = 'Segoe UI Variable Display'
FONT_MONO = 'Cascadia Mono'

_LINEAR = {
    '_name': 'linear',
    'is_light': False,
    'check_dark': False,
    'bg': '#0A0E13',
    'panel': '#111823',
    'panel_hi': '#161F2C',
    'input': '#0D141C',
    'shell_bg': '#0C1219',
    'border': '#1F2B3A',
    'border_hi': '#2C3D51',
    'text': '#E4EDF7',
    'text_dim': '#9AAABD',
    'muted': '#6C7F94',
    'accent': '#4C8DFF',
    'accent_hi': '#6EA4FF',
    'accent_dim': '#1E3A66',
    'cyan': '#31D0E0',
    'good': '#34D399',
    'warn': '#F2B544',
    'bad': '#F0616D',
    'grid': '#1B2532',
    'log_bg': '#080C11',
    'log_fg': '#A9BCCE',
    'drop_bg': '#0B1219',
    'drop_hot_bg': '#0E1826',
    'progress_track': '#0C1219',
    'scroll_hover': '#3C5372',
    'disabled_bg': '#101720',
    'disabled_fg': '#4C5D70',
    'primary_fg': '#06121F',
    'primary_border': '#6EA4FF',
    'primary_pressed': '#3B78E7',
    'primary_disabled_fg': '#7C93AE',
    'primary_disabled_border': '#24405F',
    'segment_bg': '#1E3A66',
    'segment_fg': '#CFE2FF',
    'segment_border': '#2E5A96',
    'badge_good_fg': '#34D399',
    'badge_good_bg': '#10291F',
    'badge_good_border': '#1E5A42',
    'badge_warn_bg': '#2A2113',
    'badge_warn_border': '#5C451C',
    'btn_hover': '#1D2836',
    'btn_hover_border': '#3A5070',
    'btn_pressed': '#16202C',
    'overlay_bg': 'rgba(12, 16, 24, 0.78)',
    'overlay_fg': '#E4EDF7',
    'overlay_rgba': (12, 16, 24, 185),
    'title_size': '19pt',
    'title_spacing': '0.2px',
    'card_spacing': '1.2px',
    'stat_size': '16pt',
    'radius_card': '14px',
    'radius_shell': '10px',
    'segment_radius': '8px',
    'radius_btn': '9px',
    'radius_input': '9px',
    'radius_badge': '9px',
    'radius_skin': '11px',
    'radius_check': '4px',
    'radius_log': '10px',
    'radius_progress': '6px',
    'radius_tooltip': '6px',
    'radius_slider_handle': '7px',
    'progress_h': '10px',
    'card_fill': '#111823',
    'card_border': '1px solid #1F2B3A',
    'card_radius': '14px',
    'log_border': '1px solid #1F2B3A',
    'curve': '#4C8DFF',
    'curve_fill_alpha': 46,
    'curve_width': 2,
    'strip': '#F2B544',
    'strip_alpha': 230,
    'played': '#4C8DFF',
    'played_alpha': 30,
    'cut': '#F0616D',
    'cut_alpha': 165,
    'playhead': '#34D399',
    'show_guide': True,
    'target_solid': False,
    'diff_mono': False,
}

_INK = {
    '_name': 'ink',
    'is_light': False,
    'check_dark': True,
    'bg': '#000000',
    'panel': '#0C0C0C',
    'panel_hi': '#141414',
    'input': '#000000',
    'shell_bg': '#000000',
    'border': '#1AFFFFFF',
    'border_hi': '#33FFFFFF',
    'text': '#F4F4F5',
    'text_dim': '#A1A1A1',
    'muted': '#8A8A8A',
    'accent': '#FFFFFF',
    'accent_hi': '#E4E4E7',
    'accent_dim': '#2A2A2A',
    'cyan': '#F4F4F5',
    'good': '#F4F4F5',
    'warn': '#FF4D2E',
    'bad': '#FF4D2E',
    'grid': '#141414',
    'log_bg': '#000000',
    'log_fg': '#8A8A8A',
    'drop_bg': '#000000',
    'drop_hot_bg': '#000000',
    'progress_track': '#000000',
    'scroll_hover': '#5C5C5C',
    'disabled_bg': '#141414',
    'disabled_fg': '#5C5C5C',
    'primary_fg': '#000000',
    'primary_border': '#E4E4E7',
    'primary_pressed': '#D4D4D8',
    'primary_disabled_fg': '#6B6B6B',
    'primary_disabled_border': '#2A2A2A',
    'segment_bg': '#FFFFFF',
    'segment_fg': '#000000',
    'segment_border': '#FFFFFF',
    'badge_good_fg': '#8A8A8A',
    'badge_good_bg': 'transparent',
    'badge_good_border': 'transparent',
    'badge_warn_bg': 'transparent',
    'badge_warn_border': 'transparent',
    'btn_hover': '#161616',
    'btn_hover_border': '#66FFFFFF',
    'btn_pressed': '#0A0A0A',
    'overlay_bg': 'rgba(0, 0, 0, 0.85)',
    'overlay_fg': '#F4F4F5',
    'overlay_rgba': (0, 0, 0, 215),
    'title_size': '15pt',
    'title_spacing': '0px',
    'card_spacing': '0px',
    'stat_size': '22pt',
    'radius_card': '0px',
    'radius_shell': '999px',
    'segment_radius': '14px',
    'radius_btn': '9px',
    'radius_input': '9px',
    'radius_badge': '9px',
    'radius_skin': '11px',
    'radius_check': '4px',
    'radius_log': '0px',
    'radius_progress': '0px',
    'radius_tooltip': '6px',
    'radius_slider_handle': '7px',
    'progress_h': '2px',
    'card_fill': 'transparent',
    'card_border': 'none',
    'card_radius': '0px',
    'log_border': 'none',
    'curve': '#FFFFFF',
    'curve_fill_alpha': 20,
    'curve_width': 1.5,
    'strip': '#FFFFFF',
    'strip_alpha': 170,
    'played': '#FFFFFF',
    'played_alpha': 16,
    'cut': '#FF4D2E',
    'cut_alpha': 180,
    'playhead': '#FFFFFF',
    'show_guide': False,
    'target_solid': True,
    'diff_mono': True,
}

_STUDIO = {
    **_LINEAR,
    '_name': 'studio',
    'is_light': False,
    'check_dark': True,
    'bg': '#191817',
    'panel': '#22201E',
    'panel_hi': '#2B2825',
    'input': '#1B1A18',
    'shell_bg': '#1B1A18',
    'border': '#3B3733',
    'border_hi': '#524B45',
    'text': '#F4EEE7',
    'text_dim': '#D0C4B8',
    'muted': '#AA9E92',
    'accent': '#FF9C80',
    'accent_hi': '#FFB59E',
    'accent_dim': '#472E26',
    'cyan': '#A0E0C8',
    'good': '#A0E0C8',
    'warn': '#E8BB78',
    'bad': '#FF9E9A',
    'grid': '#3B3733',
    'log_bg': '#1B1A18',
    'log_fg': '#D0C4B8',
    'drop_bg': '#1B1A18',
    'drop_hot_bg': '#472E26',
    'progress_track': '#161513',
    'scroll_hover': '#776A60',
    'disabled_bg': '#252320',
    'disabled_fg': '#82776C',
    'primary_fg': '#201612',
    'primary_border': '#FFB59E',
    'primary_pressed': '#E08266',
    'primary_disabled_fg': '#A2897D',
    'primary_disabled_border': '#573B32',
    'segment_bg': '#472E26',
    'segment_fg': '#FFD1C1',
    'segment_border': '#795346',
    'badge_good_fg': '#A0E0C8',
    'badge_good_bg': '#27332B',
    'badge_good_border': '#40594A',
    'badge_warn_bg': '#362D21',
    'badge_warn_border': '#59462E',
    'btn_hover': '#35302C',
    'btn_hover_border': '#766458',
    'btn_pressed': '#211E1B',
    'overlay_bg': 'rgba(24, 22, 20, 0.84)',
    'overlay_fg': '#F4EEE7',
    'overlay_rgba': (24, 22, 20, 210),
    'title_size': '20pt',
    'title_spacing': '0px',
    'card_spacing': '0px',
    'stat_size': '21pt',
    'radius_shell': '8px',
    'segment_radius': '5px',
    'radius_progress': '3px',
    'progress_h': '5px',
    'card_fill': '#22201E',
    'card_border': '1px solid #3B3733',
    'card_radius': '10px',
    'log_border': '1px solid #3B3733',
    'curve': '#A0E0C8',
    'curve_fill_alpha': 19,
    'curve_width': 1.8,
    'strip': '#E8BB78',
    'strip_alpha': 220,
    'played': '#FF9C80',
    'played_alpha': 24,
    'cut': '#F5837F',
    'cut_alpha': 156,
    'playhead': '#FF9C80',
    'show_guide': False,
}

# Claude 暖米纸面文学排版风（#FAF9F5 画布 + #CC785C 珊瑚橙 + #181715 深棕代码日志面）
_CLAUDE = {
    **_LINEAR,
    '_name': 'claude',
    'is_light': True,
    'check_dark': False,
    'bg': '#FAF9F5',
    'panel': '#F5F0E8',
    'panel_hi': '#EFE9DE',
    'input': '#FAF9F5',
    'shell_bg': '#EFE9DE',
    'border': '#E6DFD8',
    'border_hi': '#D4C9BC',
    'text': '#141413',
    'text_dim': '#3D3D3A',
    'muted': '#6C6A64',
    'accent': '#CC785C',
    'accent_hi': '#B8664B',
    'accent_dim': '#E8E0D2',
    'cyan': '#2B8A78',
    'good': '#2E7D45',
    'warn': '#B57B0A',
    'bad': '#C64545',
    'grid': '#E6DFD8',
    'log_bg': '#181715',
    'log_fg': '#FAF9F5',
    'drop_bg': '#FAF9F5',
    'drop_hot_bg': '#F5EBE4',
    'progress_track': '#EFE9DE',
    'scroll_hover': '#B8AEA2',
    'disabled_bg': '#F2EDE4',
    'disabled_fg': '#8E8B82',
    'primary_fg': '#FFFFFF',
    'primary_border': '#CC785C',
    'primary_pressed': '#A9583E',
    'primary_disabled_fg': '#8E8B82',
    'primary_disabled_border': '#E6DFD8',
    'segment_bg': '#FAF9F5',
    'segment_fg': '#141413',
    'segment_border': '#D4C9BC',
    'badge_good_fg': '#2E7D45',
    'badge_good_bg': '#E9F5EC',
    'badge_good_border': '#B8DEC2',
    'badge_warn_bg': '#FBF3DE',
    'badge_warn_border': '#E7D096',
    'btn_hover': '#E8E0D2',
    'btn_hover_border': '#C8BCAE',
    'btn_pressed': '#DFD5C5',
    'overlay_bg': 'rgba(24, 23, 21, 0.88)',
    'overlay_fg': '#FAF9F5',
    'overlay_rgba': (24, 23, 21, 215),
    'title_size': '21pt',
    'title_spacing': '-0.6px',
    'card_spacing': '0px',
    'stat_size': '20pt',
    'radius_card': '12px',
    'radius_shell': '10px',
    'segment_radius': '7px',
    'radius_btn': '8px',
    'radius_input': '8px',
    'radius_badge': '11px',
    'radius_skin': '11px',
    'radius_check': '4px',
    'radius_log': '12px',
    'radius_progress': '4px',
    'radius_tooltip': '8px',
    'radius_slider_handle': '7px',
    'progress_h': '5px',
    'card_fill': '#F5F0E8',
    'card_border': '1px solid #E6DFD8',
    'card_radius': '12px',
    'log_border': '1px solid #252320',
    'curve': '#2B8A78',
    'curve_fill_alpha': 30,
    'curve_width': 2.0,
    'strip': '#D4873B',
    'strip_alpha': 215,
    'played': '#CC785C',
    'played_alpha': 26,
    'cut': '#C64545',
    'cut_alpha': 175,
    'playhead': '#CC785C',
    'show_guide': False,
    'target_solid': False,
    'diff_mono': False,
}

# NVIDIA 工程锐角深黑绿（#000000 底 + 严格 2px 倒角 + 单一 #76B900 亮绿强调）
_NVIDIA = {
    **_LINEAR,
    '_name': 'nvidia',
    'is_light': False,
    'check_dark': True,
    'bg': '#000000',
    'panel': '#121212',
    'panel_hi': '#1A1A1A',
    'input': '#0A0A0A',
    'shell_bg': '#0A0A0A',
    'border': '#2E2E2E',
    'border_hi': '#5E5E5E',
    'text': '#FFFFFF',
    'text_dim': '#CCCCCC',
    'muted': '#898989',
    'accent': '#76B900',
    'accent_hi': '#88D400',
    'accent_dim': '#1E3000',
    'cyan': '#BFF230',
    'good': '#BFF230',
    'warn': '#EF9100',
    'bad': '#E52020',
    'grid': '#222222',
    'log_bg': '#080808',
    'log_fg': '#D4D4D4',
    'drop_bg': '#0A0A0A',
    'drop_hot_bg': '#152400',
    'progress_track': '#1A1A1A',
    'scroll_hover': '#76B900',
    'disabled_bg': '#161616',
    'disabled_fg': '#666666',
    'primary_fg': '#000000',
    'primary_border': '#76B900',
    'primary_pressed': '#5A8D00',
    'primary_disabled_fg': '#757575',
    'primary_disabled_border': '#2E2E2E',
    'segment_bg': '#76B900',
    'segment_fg': '#000000',
    'segment_border': '#76B900',
    'badge_good_fg': '#76B900',
    'badge_good_bg': '#101E00',
    'badge_good_border': '#3F8500',
    'badge_warn_bg': '#241600',
    'badge_warn_border': '#DF6500',
    'btn_hover': '#242424',
    'btn_hover_border': '#76B900',
    'btn_pressed': '#141414',
    'overlay_bg': 'rgba(0, 0, 0, 0.86)',
    'overlay_fg': '#FFFFFF',
    'overlay_rgba': (0, 0, 0, 215),
    'title_size': '19pt',
    'title_spacing': '0.4px',
    'card_spacing': '0.6px',
    'stat_size': '20pt',
    'radius_card': '2px',
    'radius_shell': '2px',
    'segment_radius': '2px',
    'radius_btn': '2px',
    'radius_input': '2px',
    'radius_badge': '2px',
    'radius_skin': '2px',
    'radius_check': '2px',
    'radius_log': '2px',
    'radius_progress': '0px',
    'radius_tooltip': '2px',
    'radius_slider_handle': '2px',
    'progress_h': '4px',
    'card_fill': '#121212',
    'card_border': '1px solid #2E2E2E',
    'card_radius': '2px',
    'log_border': '1px solid #2E2E2E',
    'curve': '#76B900',
    'curve_fill_alpha': 32,
    'curve_width': 2.0,
    'strip': '#EF9100',
    'strip_alpha': 225,
    'played': '#76B900',
    'played_alpha': 24,
    'cut': '#E52020',
    'cut_alpha': 185,
    'playhead': '#FFFFFF',
    'show_guide': False,
    'target_solid': True,
    'diff_mono': False,
}

DEFAULT_THEME = 'studio'
THEME_NAMES = {
    'studio': 'Studio',
    'claude': 'Claude',
    'nvidia': 'NVIDIA',
    'linear': 'Linear',
    'ink': 'Ink',
}
THEMES = {
    'studio': _STUDIO,
    'claude': _CLAUDE,
    'nvidia': _NVIDIA,
    'linear': _LINEAR,
    'ink': _INK,
}
_ASSET = Path(__file__).resolve().parent / 'assets'


def _url(name: str) -> str:
    return (_ASSET / name).as_posix()

# 就地更新。不要把它换成另一个 dict。
C: dict = {}


def current() -> str:
    return str(C.get('_name', DEFAULT_THEME))


def activate(name: str | None) -> str:
    """切皮肤并返回要套到 QApplication 上的 QSS。"""
    key = name if name in THEMES else DEFAULT_THEME
    C.clear()
    C.update(THEMES[key])
    return build_qss(C)


def build_qss(c: dict) -> str:
    name = c['_name']
    ink = name == 'ink'
    studio = name == 'studio'
    claude = name == 'claude'
    nvidia = name == 'nvidia'
    if ink:
        card_line = (
            'background: transparent; border: none;'
            f' border-bottom: 1px solid {c["border"]}; border-radius: 0;'
        )
    else:
        card_line = (
            f'background: {c["card_fill"]}; border: {c["card_border"]};'
            f' border-radius: {c["card_radius"]};'
        )
    badge_good_fg = c['badge_good_fg']
    progress_chunk = (
        f'background: {c["accent"]}; border-radius: 0;'
        if name != 'linear' else
        'border-radius: 5px;'
        f' background: qlineargradient(x1:0, y1:0, x2:1, y2:0,'
        f' stop:0 {c["accent"]}, stop:1 {c["cyan"]});'
    )
    badge_pad = '0px 2px' if ink else '3px 9px'
    drop_style = 'solid' if (ink or claude or nvidia) else 'dashed'
    ghost_style = 'solid' if (ink or studio or claude or nvidia) else 'dashed'
    check_icon = _url('check-dark.png' if c.get('check_dark') else 'check-light.png')
    up_icon = _url('arrow-up-dark.png' if c.get('is_light') else 'arrow-up.png')
    down_icon = _url('arrow-down-dark.png' if c.get('is_light') else 'arrow-down.png')
    studio_qss = f"""
QFrame#TimelineCard {{ background: {c['input']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QLabel#AppTitle {{ font-weight: 700; }}
QLabel#CardTitle {{ color: {c['text']}; font-size: 11pt; }}
QLabel#StatValue {{ font-family: "{FONT_MONO}", Consolas, "Microsoft YaHei UI"; }}
QProgressBar {{ min-height: 5px; max-height: 5px; border-radius: 3px; }}
QPushButton#Danger:disabled {{ color: {c['disabled_fg']}; }}
QLabel#Mono {{ font-family: "{FONT_MONO}", Consolas, "Microsoft YaHei UI"; }}
QPushButton#Ghost {{ border-color: transparent; background: {c['panel_hi']}; }}
QPushButton#Ghost:hover {{ border-color: {c['border_hi']}; background: {c['btn_hover']}; }}
QPushButton#Ghost:disabled {{ color: {c['disabled_fg']}; }}
""" if studio else ''
    claude_qss = """
QLabel#AppTitle { font-family: "Georgia", "Cambria", "Times New Roman", serif; font-weight: 400; letter-spacing: -0.6px; }
QLabel#EmptyTitle { font-family: "Georgia", "Cambria", "Times New Roman", serif; font-weight: 400; letter-spacing: -0.3px; }
QFrame#TimelineCard { background: #FAF9F5; border: 1px solid #E6DFD8; border-radius: 12px; }
QLabel#CardTitle { color: #252523; font-size: 10pt; font-weight: 600; }
QPushButton { background: #FAF9F5; border: 1px solid #E6DFD8; }
QPushButton:hover { background: #EFE9DE; border-color: #D4C9BC; }
QPushButton#Ghost { background: transparent; border: 1px solid #E6DFD8; color: #3D3D3A; }
QPushButton#Ghost:hover { background: #EFE9DE; border-color: #CC785C; color: #141413; }
QPushButton#Primary:disabled { background: #E6DFD8; border-color: #E6DFD8; color: #8E8B82; }
QComboBox QAbstractItemView, QMenu { background: #FAF9F5; border: 1px solid #D4C9BC; }
QToolTip { background: #181715; border: 1px solid #252320; color: #FAF9F5; }
QProgressBar { min-height: 5px; max-height: 5px; border-radius: 3px; }
""" if claude else ''
    nvidia_qss = f"""
QFrame#TimelineCard {{ background: #0A0A0A; border: 1px solid #2E2E2E; border-top: 2px solid #76B900; border-radius: 2px; }}
QLabel#AppTitle {{ font-weight: 700; letter-spacing: 0.4px; }}
QLabel#CardTitle {{ color: #FFFFFF; font-size: 9.5pt; font-weight: 700; border-left: 3px solid #76B900; padding-left: 7px; }}
QLabel#StatValue {{ font-family: "{FONT_MONO}", Consolas, "Microsoft YaHei UI"; font-weight: 700; }}
QPushButton#Primary {{ font-weight: 700; }}
QPushButton#Segment:checked {{ font-weight: 700; }}
QPushButton#Ghost {{ background: transparent; border: 1px solid #5E5E5E; color: #CCCCCC; }}
QPushButton#Ghost:hover {{ border-color: #76B900; color: #FFFFFF; background: #1A1A1A; }}
QPushButton#Ghost:checked {{ background: #1E3000; border-color: #76B900; color: #FFFFFF; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 2px solid #76B900; padding: 5px 9px; }}
QProgressBar {{ min-height: 4px; max-height: 4px; border-radius: 0px; }}
QSlider::groove:horizontal, QSlider::sub-page:horizontal {{ border-radius: 0px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{ border-radius: 1px; }}
""" if nvidia else ''
    return f"""
* {{
    font-family: "{FONT_UI}", "Segoe UI", "Microsoft YaHei UI";
    font-size: 10.5pt;
    color: {c['text']};
    outline: none;
}}
QWidget#Root, QMainWindow, QDialog, QMessageBox {{ background: {c['bg']}; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {c['border_hi']}; border-radius: 4px; min-height: 32px;
}}
QScrollBar::handle:vertical:hover {{ background: {c['scroll_hover']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; }}
QScrollBar::handle:horizontal {{
    background: {c['border_hi']}; border-radius: 4px; min-width: 28px;
}}

QFrame#Card, QFrame#TimelineCard {{
    {card_line}
}}
QLabel#CardTitle {{
    font-size: 9pt; font-weight: 600; color: {c['muted']};
    letter-spacing: {c['card_spacing']};
}}
QLabel#EmptyTitle {{ font-size: 17pt; font-weight: 600; }}
QLabel#CardHint {{ color: {c['muted']}; font-size: 9pt; }}
QLabel#FieldLabel {{ color: {c['text_dim']}; font-size: 9.5pt; }}
QLabel#Value {{ color: {c['text']}; }}
QLabel#StatValue {{
    font-size: {c['stat_size']}; font-weight: 600; color: {c['text']};
}}
QLabel#Mono {{
    font-family: "{FONT_MONO}", Consolas, monospace; color: {c['text']};
}}

QLabel#AppTitle {{
    font-size: {c['title_size']}; font-weight: 600;
    letter-spacing: {c['title_spacing']};
}}
QLabel#AppSub {{ color: {c['muted']}; font-size: 9.5pt; }}
QLabel#Badge {{
    background: transparent; border: {'none' if ink else f'1px solid {c["border"]}'};
    border-radius: {c['radius_badge']}; padding: {badge_pad}; color: {c['muted']};
    font-size: 8.5pt;
}}
QLabel#BadgeGood {{
    background: {c['badge_good_bg']}; border: 1px solid {c['badge_good_border']};
    border-radius: {c['radius_badge']}; padding: {badge_pad}; color: {badge_good_fg}; font-size: 8.5pt;
}}
QLabel#BadgeWarn {{
    background: {c['badge_warn_bg']}; border: 1px solid {c['badge_warn_border']};
    border-radius: {c['radius_badge']}; padding: {badge_pad}; color: {c['warn']}; font-size: 8.5pt;
}}

QPushButton {{
    background: {c['panel_hi']};
    border: 1px solid {c['border_hi']};
    border-radius: {c['radius_btn']};
    padding: 7px 14px;
    color: {c['text']};
}}
QPushButton:hover {{ background: {c['btn_hover']}; border-color: {c['btn_hover_border']}; }}
QPushButton:pressed {{ background: {c['btn_pressed']}; }}
QPushButton:checked {{
    background: {c['accent_dim']}; border-color: {c['accent']}; color: {c['text']};
}}
QPushButton:disabled {{
    background: {c['disabled_bg']}; border-color: {c['border']}; color: {c['disabled_fg']};
}}
QPushButton#Primary {{
    background: {c['accent']}; border: 1px solid {c['primary_border']};
    font-weight: 600; color: {c['primary_fg']};
}}
QPushButton#Primary:hover {{ background: {c['accent_hi']}; border-color: {c['accent_hi']}; }}
QPushButton#Primary:pressed {{ background: {c['primary_pressed']}; border-color: {c['primary_pressed']}; }}
QPushButton#Primary:disabled {{
    background: {c['accent_dim']}; border-color: {c['primary_disabled_border']};
    color: {c['primary_disabled_fg']};
}}
QPushButton#Ghost {{
    background: transparent; border: 1px {ghost_style} {c['border_hi']};
    color: {c['text_dim']};
}}
QPushButton#Ghost:hover {{ border-color: {c['accent']}; color: {c['text']}; }}
QPushButton#Ghost:checked {{
    background: {c['accent_dim']}; border-color: {c['accent']}; color: {c['text']};
}}
QPushButton#Danger {{
    background: {'transparent' if ink else c['panel_hi']};
    border: {'none' if ink else f'1px solid {c["border_hi"]}'};
    color: {c['muted'] if ink else c['text']};
}}
QPushButton#Danger:hover {{
    border-color: {c['bad']}; color: {c['bad']};
    background: {'transparent' if ink else c['btn_hover']};
}}
QPushButton#Skin {{
    background: transparent;
    border: 1px solid {c['border_hi']};
    border-radius: {c['radius_skin']};
    padding: 2px 10px;
    min-height: 22px;
    color: {c['muted']};
    font-size: 8.5pt;
}}
QPushButton#Skin:hover {{
    color: {c['text']};
    border-color: {c['text']};
    background: transparent;
}}

QPushButton#Segment {{
    background: transparent; border: 1px solid transparent;
    border-radius: {c['segment_radius']}; padding: 6px 10px; color: {c['text_dim']};
    min-height: 20px;
}}
QPushButton#Segment:hover {{ color: {c['text']}; }}
QPushButton#Segment:checked {{
    background: {c['segment_bg']};
    border-color: {c['segment_border']};
    border-radius: {c['segment_radius']};
    color: {c['segment_fg']};
    font-weight: 600;
}}
QPushButton#Segment:checked:hover {{ color: {c['segment_fg']}; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {c['input']};
    border: 1px solid {c['border']};
    border-radius: {c['radius_input']};
    padding: 6px 10px;
    min-height: 24px;
    selection-background-color: {c['accent_dim']};
    selection-color: {c['text']};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {c['accent']};
}}
QLineEdit:read-only {{ color: {c['text_dim']}; }}
QLineEdit#Drop {{
    border: 1px {drop_style} {c['border_hi']}; background: {c['drop_bg']};
}}
QLineEdit#Drop[hot="true"] {{
    border-color: {c['accent']}; background: {c['drop_hot_bg']}; color: {c['accent_hi']};
}}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background: {c['panel_hi']}; border: 1px solid {c['border_hi']};
    selection-background-color: {c['accent_dim']};
    selection-color: {c['text']}; padding: 4px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background: {c['panel_hi']}; border: none; width: 14px;
    border-radius: {c['radius_check']}; margin: 1px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({up_icon}); width: 8px; height: 5px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({down_icon}); width: 8px; height: 5px;
}}

QProgressBar {{
    background: {c['progress_track']}; border: 1px solid {c['border']};
    border-radius: {c['radius_progress']}; height: {c['progress_h']};
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{ {progress_chunk} }}

QPlainTextEdit#Log {{
    background: {c['log_bg']}; border: {c['log_border']};
    border-radius: {c['radius_log']};
    font-family: "{FONT_MONO}", Consolas, "Microsoft YaHei UI", monospace; font-size: 9pt;
    color: {c['log_fg']}; padding: 8px;
}}

QCheckBox {{ color: {c['text_dim']}; spacing: 8px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: {c['radius_check']};
    border: 1px solid {c['border_hi']}; background: {c['input']};
}}
QCheckBox::indicator:checked {{
    background: {c['accent']}; border-color: {c['primary_border']};
    image: url({check_icon});
}}
QToolTip {{
    background: {c['panel_hi']}; border: 1px solid {c['border_hi']};
    color: {c['text']}; padding: 5px; border-radius: {c['radius_tooltip']};
}}
QSplitter::handle {{ background: transparent; width: 8px; }}
QFrame#Divider {{ background: {c['border']}; max-height: 1px; border: none; }}

QSlider::groove:horizontal {{
    height: 4px; border-radius: 2px; background: {c['input'] if not ink else '#141414'};
}}
QSlider::sub-page:horizontal {{
    height: 4px; border-radius: 2px; background: {c['accent']};
}}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0; border-radius: {c['radius_slider_handle']};
    background: {c['accent_hi']}; border: 1px solid {c['accent_hi']};
}}
QSlider::handle:horizontal:hover {{ background: {c['text']}; }}
QSlider::groove:horizontal:disabled {{ background: {c['border']}; }}
QSlider::sub-page:horizontal:disabled {{ background: {c['border_hi']}; }}
QSlider::handle:horizontal:disabled {{ background: {c['border_hi']}; }}

QPushButton:focus, QPushButton#Ghost:focus, QPushButton#Skin:focus,
QPushButton#Segment:focus {{ border-color: {c['accent_hi']}; }}
QCheckBox:focus::indicator {{ border-color: {c['accent_hi']}; }}
QMenu {{ background: {c['panel_hi']}; border: 1px solid {c['border_hi']}; padding: 4px; }}
QMenu::item {{ padding: 6px 15px 6px 25px; }}
QMenu::item:selected {{ background: {c['accent_dim']}; }}
QPushButton#Disclosure {{ text-align: left; }}
QComboBox::down-arrow {{ image: url({down_icon}); width: 8px; height: 5px; }}
{studio_qss}{claude_qss}{nvidia_qss}
"""


QSS = activate(DEFAULT_THEME)
