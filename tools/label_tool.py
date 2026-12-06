"""TensorRIFE 视频体感与补帧效果轻量标注工具（本地 HTTP 服务 + 自包含单页 HTML）。

特点：
* 完全不复制、不搬运任何视频文件，只把真实绝对路径与标签写入
  ``D:\\VSCODE\\TensorRIFE\\bench\\dataset_labels.json``；
* 通过系统原生选择框或直接粘贴路径获取 100% 真实绝对路径，递归扫描常见视频格式；
* 支持 HTTP Range（206 Partial Content）流式播放、0.25×/0.5×/1× 慢放、逐帧微调、
  快捷键打标（1正常 / 2异常 / 3补得好 / 4补得差）与自动跳下一条；
* 若浏览器不支持某编码（如部分 MKV / 10-bit HEVC），可一键调用系统默认播放器打开。

运行方式：
    .venv\\Scripts\\python.exe tools\\label_tool.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import socket
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT / 'bench' / 'dataset_labels.json'
VIDEO_EXTS = frozenset({'.mp4', '.mkv', '.mov', '.webm', '.avi', '.ts', '.m4v', '.flv'})
VALID_LABELS = ('normal', 'abnormal', 'interp_good', 'interp_bad')


class LabelStore:
    """线程安全的标注 JSON 存储（不搬运视频，仅记录绝对路径与标签）。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._items: dict[str, dict] = {}
        self._order: list[str] = []
        self._load()

    @staticmethod
    def _norm_key(p: Path) -> str:
        try:
            return str(p.resolve()).lower()
        except OSError:
            return str(p).lower()

    def _load(self) -> None:
        if not self.db_path.is_file():
            return
        try:
            raw = json.loads(self.db_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        entries = raw.get('items', []) if isinstance(raw, dict) else []
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get('path'):
                continue
            p = Path(str(entry['path']))
            key = self._norm_key(p)
            if key in self._items:
                continue
            lbl = entry.get('label')
            self._items[key] = {
                'id': key,
                'path': str(p),
                'name': p.name,
                'dir': str(p.parent),
                'label': lbl if lbl in VALID_LABELS else '',
                'note': str(entry.get('note') or ''),
                'size': int(entry.get('size') or 0),
                'mtime_ns': int(entry.get('mtime_ns') or 0),
                'updated_at': str(entry.get('updated_at') or ''),
            }
            self._order.append(key)

    def _save_locked(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'version': 1,
            'updated_at': datetime.now().isoformat(timespec='seconds'),
            'labels_schema': {
                'normal': '帧率体感正常',
                'abnormal': '帧率体感异常（卡顿/重复帧/伪高帧率等）',
                'interp_good': '补帧效果好',
                'interp_bad': '补帧效果差（坏块/模糊/闪烁/截肢等）',
            },
            'items': [
                {
                    'path': self._items[k]['path'],
                    'label': self._items[k]['label'],
                    'note': self._items[k]['note'],
                    'size': self._items[k]['size'],
                    'mtime_ns': self._items[k]['mtime_ns'],
                    'updated_at': self._items[k]['updated_at'],
                }
                for k in self._order
                if k in self._items
            ],
        }
        tmp = self.db_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(self.db_path)

    def list_items(self) -> list[dict]:
        with self._lock:
            out = []
            for k in self._order:
                it = dict(self._items[k])
                it['exists'] = Path(it['path']).is_file()
                out.append(it)
            return out

    def get_path(self, item_id: str) -> Path | None:
        with self._lock:
            it = self._items.get(item_id)
            return Path(it['path']) if it else None

    def add_paths(self, raw_paths: list[str], recursive: bool = True) -> dict:
        added = 0
        skipped = 0
        found_files: list[Path] = []
        for raw in raw_paths:
            cleaned = str(raw).strip().strip('"').strip("'")
            if not cleaned:
                continue
            p = Path(cleaned)
            if p.is_file():
                if p.suffix.lower() in VIDEO_EXTS:
                    found_files.append(p)
            elif p.is_dir():
                it = p.rglob('*') if recursive else p.glob('*')
                for child in sorted(it):
                    if child.is_file() and child.suffix.lower() in VIDEO_EXTS:
                        found_files.append(child)
        with self._lock:
            for fp in found_files:
                try:
                    resolved = fp.resolve()
                    st = resolved.stat()
                except OSError:
                    continue
                key = self._norm_key(resolved)
                if key in self._items:
                    skipped += 1
                    continue
                self._items[key] = {
                    'id': key,
                    'path': str(resolved),
                    'name': resolved.name,
                    'dir': str(resolved.parent),
                    'label': '',
                    'note': '',
                    'size': int(st.st_size),
                    'mtime_ns': int(st.st_mtime_ns),
                    'updated_at': '',
                }
                self._order.append(key)
                added += 1
            if added:
                self._save_locked()
        return {'added': added, 'skipped': skipped, 'total': len(self._order)}

    def update_item(self, item_id: str, label: str | None = None, note: str | None = None) -> dict | None:
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                return None
            if label is not None:
                it['label'] = label if label in VALID_LABELS else ''
            if note is not None:
                it['note'] = str(note)
            it['updated_at'] = datetime.now().isoformat(timespec='seconds')
            self._save_locked()
            res = dict(it)
            res['exists'] = Path(it['path']).is_file()
            return res

    def remove_item(self, item_id: str) -> bool:
        with self._lock:
            if item_id not in self._items:
                return False
            del self._items[item_id]
            self._order = [k for k in self._order if k != item_id]
            self._save_locked()
            return True


def _pick_native_folder() -> list[str]:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    try:
        folder = filedialog.askdirectory(title='选择要递归扫描的视频文件夹')
        return [folder] if folder else []
    finally:
        root.destroy()


def _pick_native_files() -> list[str]:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    try:
        files = filedialog.askopenfilenames(
            title='选择一个或多个视频文件',
            filetypes=[('视频文件', '*.mp4 *.mkv *.mov *.webm *.avi *.ts *.m4v *.flv'), ('所有文件', '*.*')],
        )
        return list(files) if files else []
    finally:
        root.destroy()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TensorRIFE 视频标注工作台</title>
<style>
  :root {
    --bg: #121316;
    --panel: #1a1c22;
    --panel2: #22252e;
    --border: #2e323e;
    --text: #e8eaef;
    --muted: #9399a8;
    --accent: #6ea8fe;
    --c-normal: #3fb950;
    --c-abnormal: #f85149;
    --c-good: #58a6ff;
    --c-bad: #f0883e;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font: 13px/1.45 "Segoe UI", "Microsoft YaHei UI", sans-serif; }
  .app { display: flex; flex-direction: column; height: 100vh; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  header h1 { font-size: 15px; margin: 0 8px 0 0; font-weight: 600; }
  button, select, input {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font: inherit; outline: none;
  }
  button { cursor: pointer; transition: border-color .15s, background .15s; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #264f78; border-color: #3a76b5; }
  button.primary:hover { background: #2e6091; }
  .path-box { display: flex; gap: 6px; flex: 1; min-width: 240px; max-width: 520px; }
  .path-box input { flex: 1; min-width: 0; }
  .stats { display: flex; gap: 8px; margin-left: auto; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
  .stats b { color: var(--text); }
  .main { display: flex; flex: 1; min-height: 0; }
  .sidebar {
    width: 340px; min-width: 260px; display: flex; flex-direction: column;
    background: var(--panel); border-right: 1px solid var(--border);
  }
  .filter-bar { display: flex; gap: 6px; padding: 8px; border-bottom: 1px solid var(--border); }
  .filter-bar input { flex: 1; min-width: 0; }
  .list { flex: 1; overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
  .item {
    display: flex; align-items: center; gap: 8px; padding: 7px 9px; border-radius: 6px;
    border: 1px solid transparent; cursor: pointer; background: transparent;
  }
  .item:hover { background: var(--panel2); }
  .item.active { background: #232a38; border-color: var(--accent); }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: #4a505e; }
  .dot.normal { background: var(--c-normal); }
  .dot.abnormal { background: var(--c-abnormal); }
  .dot.interp_good { background: var(--c-good); }
  .dot.interp_bad { background: var(--c-bad); }
  .item-info { flex: 1; min-width: 0; }
  .item-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: 500; }
  .item-dir { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item-del { padding: 2px 6px; font-size: 11px; color: var(--muted); border: none; background: transparent; }
  .item-del:hover { color: var(--c-abnormal); }
  .stage { flex: 1; display: flex; flex-direction: column; min-width: 0; padding: 12px 16px; gap: 10px; overflow-y: auto; }
  .video-wrap {
    flex: 1; min-height: 280px; background: #090a0d; border: 1px solid var(--border);
    border-radius: 10px; display: flex; align-items: center; justify-content: center;
    position: relative; overflow: hidden;
  }
  video { max-width: 100%; max-height: 100%; width: 100%; height: 100%; object-fit: contain; }
  .empty-hint { color: var(--muted); text-align: center; padding: 24px; }
  .meta-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 12px; color: var(--muted);
  }
  .meta-path { font-family: Consolas, monospace; color: var(--text); word-break: break-all; }
  .ctrl-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .rate-btn.active { border-color: var(--accent); color: var(--accent); }
  .label-bar {
    display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 10px;
    padding: 10px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  }
  .lbl-btn {
    padding: 11px 10px; font-weight: 600; border-radius: 8px; border: 1px solid var(--border);
    display: flex; flex-direction: column; align-items: center; gap: 2px;
  }
  .lbl-btn small { font-weight: 400; font-size: 11px; color: var(--muted); }
  .lbl-btn[data-lbl="normal"].active { background: rgba(63,185,80,.2); border-color: var(--c-normal); color: #7ee787; }
  .lbl-btn[data-lbl="abnormal"].active { background: rgba(248,81,73,.2); border-color: var(--c-abnormal); color: #ffa198; }
  .lbl-btn[data-lbl="interp_good"].active { background: rgba(88,166,255,.2); border-color: var(--c-good); color: #a5d6ff; }
  .lbl-btn[data-lbl="interp_bad"].active { background: rgba(240,136,62,.2); border-color: var(--c-bad); color: #ffa657; }
  .note-row { display: flex; gap: 8px; align-items: center; }
  .note-row input { flex: 1; }
  .toast { font-size: 12px; color: var(--accent); min-height: 18px; }
  .db-foot { font-size: 11px; color: var(--muted); padding: 6px 10px; border-top: 1px solid var(--border); }
</style>
</head>
<body>
<div class="app">
  <header>
    <h1>TensorRIFE 视频标注</h1>
    <button class="primary" id="btn-folder">+ 添加文件夹</button>
    <button id="btn-files">+ 添加视频</button>
    <div class="path-box">
      <input id="paste-path" placeholder="或直接粘贴视频/文件夹路径，回车导入（不搬运文件）" />
      <button id="btn-paste">导入</button>
    </div>
    <div class="stats" id="stats"></div>
  </header>

  <div class="main">
    <aside class="sidebar">
      <div class="filter-bar">
        <select id="filter-label">
          <option value="all">全部</option>
          <option value="unlabeled">未标注</option>
          <option value="normal">帧率正常</option>
          <option value="abnormal">体感异常</option>
          <option value="interp_good">补帧效果好</option>
          <option value="interp_bad">补帧效果差</option>
        </select>
        <input id="search-box" placeholder="搜索文件名/目录…" />
      </div>
      <div class="list" id="video-list"></div>
      <div class="db-foot" id="db-foot"></div>
    </aside>

    <main class="stage">
      <div class="video-wrap" id="video-wrap">
        <video id="player" controls loop playsinline style="display:none;"></video>
        <div class="empty-hint" id="empty-hint">
          点击左上角「+ 添加文件夹」或「+ 添加视频」，或粘贴路径导入。<br />
          所有标注仅记录真实路径到 JSON，绝不复制或移动原视频。
        </div>
      </div>

      <div class="meta-bar">
        <span class="meta-path" id="cur-path">未选择视频</span>
        <div class="ctrl-row">
          <button class="rate-btn" data-rate="0.25">0.25×</button>
          <button class="rate-btn" data-rate="0.5">0.5×</button>
          <button class="rate-btn active" data-rate="1">1.0×</button>
          <button id="btn-prev" title="快捷键 A / ↑">上一条</button>
          <button id="btn-next" title="快捷键 D / ↓">下一条</button>
          <button id="btn-sys-open" title="若浏览器无法解码（如部分 MKV/10bit），用系统播放器打开">系统播放器打开</button>
          <label style="display:flex;align-items:center;gap:4px;cursor:pointer;">
            <input type="checkbox" id="auto-next" checked /> 打标后自动下一条
          </label>
        </div>
      </div>

      <div class="label-bar">
        <button class="lbl-btn" data-lbl="normal"><span>帧率正常</span><small>快捷键 1</small></button>
        <button class="lbl-btn" data-lbl="abnormal"><span>体感异常</span><small>快捷键 2</small></button>
        <button class="lbl-btn" data-lbl="interp_good"><span>补帧效果好</span><small>快捷键 3</small></button>
        <button class="lbl-btn" data-lbl="interp_bad"><span>补帧效果差</span><small>快捷键 4</small></button>
      </div>

      <div class="note-row">
        <input id="note-input" placeholder="可选简短备注（例如：12s处轻微卡顿 / 粒子闪烁，回车保存）" />
        <button id="btn-save-note">保存备注</button>
        <button id="btn-clear-lbl" title="快捷键 0">清除标签</button>
      </div>
      <div class="toast" id="toast"></div>
    </main>
  </div>
</div>

<script>
const LABEL_NAMES = {
  '': '未标注',
  normal: '帧率正常',
  abnormal: '体感异常',
  interp_good: '补帧效果好',
  interp_bad: '补帧效果差',
};

let allItems = [];
let filteredItems = [];
let currentId = null;
let playRate = 1.0;

const player = document.getElementById('player');
const emptyHint = document.getElementById('empty-hint');
const toastEl = document.getElementById('toast');

function showToast(msg) {
  toastEl.textContent = msg;
}

async function api(url, opts = {}) {
  const r = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  return await r.json();
}

async function refreshList(keepId = currentId) {
  const data = await api('/api/items');
  allItems = data.items || [];
  document.getElementById('db-foot').textContent = '实时落盘：' + (data.db_path || '');
  renderStats();
  applyFilter(keepId);
}

function renderStats() {
  const cnt = { total: allItems.length, unlabeled: 0, normal: 0, abnormal: 0, interp_good: 0, interp_bad: 0 };
  for (const it of allItems) {
    if (!it.label) cnt.unlabeled++;
    else if (cnt[it.label] !== undefined) cnt[it.label]++;
  }
  document.getElementById('stats').innerHTML =
    `共 <b>${cnt.total}</b> · 未标 <b>${cnt.unlabeled}</b> · ` +
    `<span style="color:var(--c-normal)">正常 <b>${cnt.normal}</b></span> · ` +
    `<span style="color:var(--c-abnormal)">异常 <b>${cnt.abnormal}</b></span> · ` +
    `<span style="color:var(--c-good)">补得好 <b>${cnt.interp_good}</b></span> · ` +
    `<span style="color:var(--c-bad)">补得差 <b>${cnt.interp_bad}</b></span>`;
}

function applyFilter(preferId = currentId) {
  const fLbl = document.getElementById('filter-label').value;
  const q = document.getElementById('search-box').value.trim().toLowerCase();
  filteredItems = allItems.filter(it => {
    if (fLbl === 'unlabeled' && it.label) return false;
    if (fLbl !== 'all' && fLbl !== 'unlabeled' && it.label !== fLbl) return false;
    if (q && !it.name.toLowerCase().includes(q) && !it.dir.toLowerCase().includes(q)) return false;
    return true;
  });
  renderList();
  if (preferId && filteredItems.some(x => x.id === preferId)) {
    selectItem(preferId, false);
  } else if (filteredItems.length > 0) {
    selectItem(filteredItems[0].id, false);
  } else {
    currentId = null;
    player.pause();
    player.removeAttribute('src');
    player.style.display = 'none';
    emptyHint.style.display = 'block';
    document.getElementById('cur-path').textContent = '当前筛选下无视频';
    updateLabelButtons('');
  }
}

function renderList() {
  const box = document.getElementById('video-list');
  box.innerHTML = '';
  for (const it of filteredItems) {
    const row = document.createElement('div');
    row.className = 'item' + (it.id === currentId ? ' active' : '');
    row.dataset.id = it.id;
    row.innerHTML = `
      <span class="dot ${it.label || ''}" title="${LABEL_NAMES[it.label || '']}"></span>
      <div class="item-info">
        <div class="item-name">${it.exists ? '' : '[缺失] '}${escapeHtml(it.name)}</div>
        <div class="item-dir">${escapeHtml(it.dir)}</div>
      </div>
      <button class="item-del" title="仅从列表移除（不删硬盘文件）">×</button>
    `;
    row.addEventListener('click', (e) => {
      if (e.target.classList.contains('item-del')) return;
      selectItem(it.id, true);
    });
    row.querySelector('.item-del').addEventListener('click', async (e) => {
      e.stopPropagation();
      await api('/api/remove', { method: 'POST', body: JSON.stringify({ id: it.id }) });
      showToast('已从标注列表移除：' + it.name);
      await refreshList(currentId === it.id ? null : currentId);
    });
    box.appendChild(row);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function selectItem(id, autoplay = true) {
  const it = allItems.find(x => x.id === id);
  if (!it) return;
  const changed = currentId !== id;
  currentId = id;
  document.querySelectorAll('.item').forEach(el => el.classList.toggle('active', el.dataset.id === id));
  const activeEl = document.querySelector('.item.active');
  if (activeEl) activeEl.scrollIntoView({ block: 'nearest' });

  document.getElementById('cur-path').textContent = it.path;
  document.getElementById('note-input').value = it.note || '';
  updateLabelButtons(it.label || '');

  if (changed || !player.src) {
    emptyHint.style.display = 'none';
    player.style.display = 'block';
    player.src = '/video?id=' + encodeURIComponent(id);
    player.playbackRate = playRate;
    if (autoplay) player.play().catch(() => {});
  }
}

function updateLabelButtons(lbl) {
  document.querySelectorAll('.lbl-btn').forEach(b => b.classList.toggle('active', b.dataset.lbl === lbl));
}

async function setLabel(lbl) {
  if (!currentId) return;
  const note = document.getElementById('note-input').value;
  const res = await api('/api/label', {
    method: 'POST',
    body: JSON.stringify({ id: currentId, label: lbl, note }),
  });
  if (res.item) {
    const idx = allItems.findIndex(x => x.id === currentId);
    if (idx >= 0) allItems[idx] = res.item;
    renderStats();
    updateLabelButtons(res.item.label || '');
    showToast(`已标记「${LABEL_NAMES[res.item.label || '']}」：${res.item.name}`);

    const curPos = filteredItems.findIndex(x => x.id === currentId);
    const autoNext = document.getElementById('auto-next').checked;
    const fLbl = document.getElementById('filter-label').value;
    if (fLbl === 'unlabeled' && res.item.label) {
      const nextId = (filteredItems[curPos + 1] || filteredItems[curPos - 1] || {}).id || null;
      applyFilter(nextId);
    } else {
      renderList();
      if (autoNext && lbl && curPos >= 0 && curPos + 1 < filteredItems.length) {
        selectItem(filteredItems[curPos + 1].id, true);
      }
    }
  }
}

function stepItem(delta) {
  if (!filteredItems.length) return;
  const idx = filteredItems.findIndex(x => x.id === currentId);
  const next = Math.max(0, Math.min(filteredItems.length - 1, (idx < 0 ? 0 : idx) + delta));
  selectItem(filteredItems[next].id, true);
}

document.getElementById('btn-folder').addEventListener('click', async () => {
  showToast('正在打开文件夹选择框…');
  const r = await api('/api/pick_folder', { method: 'POST' });
  showToast(`导入完成：新增 ${r.added || 0} 个视频（已存在跳过 ${r.skipped || 0}）`);
  await refreshList(currentId);
});

document.getElementById('btn-files').addEventListener('click', async () => {
  showToast('正在打开视频选择框…');
  const r = await api('/api/pick_files', { method: 'POST' });
  showToast(`导入完成：新增 ${r.added || 0} 个视频（已存在跳过 ${r.skipped || 0}）`);
  await refreshList(currentId);
});

async function importPasted() {
  const inp = document.getElementById('paste-path');
  const val = inp.value.trim();
  if (!val) return;
  const r = await api('/api/add_paths', { method: 'POST', body: JSON.stringify({ paths: [val] }) });
  inp.value = '';
  showToast(`导入完成：新增 ${r.added || 0} 个视频（已存在跳过 ${r.skipped || 0}）`);
  await refreshList(currentId);
}
document.getElementById('btn-paste').addEventListener('click', importPasted);
document.getElementById('paste-path').addEventListener('keydown', e => { if (e.key === 'Enter') importPasted(); });

document.getElementById('filter-label').addEventListener('change', () => applyFilter(currentId));
document.getElementById('search-box').addEventListener('input', () => applyFilter(currentId));

document.querySelectorAll('.lbl-btn').forEach(b => b.addEventListener('click', () => setLabel(b.dataset.lbl)));
document.getElementById('btn-clear-lbl').addEventListener('click', () => setLabel(''));
document.getElementById('btn-save-note').addEventListener('click', () => {
  const it = allItems.find(x => x.id === currentId);
  if (it) setLabel(it.label || '');
});
document.getElementById('note-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') {
    const it = allItems.find(x => x.id === currentId);
    if (it) setLabel(it.label || '');
  }
});

document.getElementById('btn-prev').addEventListener('click', () => stepItem(-1));
document.getElementById('btn-next').addEventListener('click', () => stepItem(1));
document.getElementById('btn-sys-open').addEventListener('click', async () => {
  if (!currentId) return;
  await api('/api/open_external', { method: 'POST', body: JSON.stringify({ id: currentId }) });
  showToast('已调用系统默认播放器打开');
});

document.querySelectorAll('.rate-btn').forEach(b => {
  b.addEventListener('click', () => {
    playRate = parseFloat(b.dataset.rate);
    player.playbackRate = playRate;
    document.querySelectorAll('.rate-btn').forEach(x => x.classList.toggle('active', x === b));
  });
});

player.addEventListener('error', () => {
  showToast('当前视频编码浏览器暂不支持直接播放，可点右侧「系统播放器打开」预览。');
});

window.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  if (e.key === '1') { e.preventDefault(); setLabel('normal'); }
  else if (e.key === '2') { e.preventDefault(); setLabel('abnormal'); }
  else if (e.key === '3') { e.preventDefault(); setLabel('interp_good'); }
  else if (e.key === '4') { e.preventDefault(); setLabel('interp_bad'); }
  else if (e.key === '0') { e.preventDefault(); setLabel(''); }
  else if (e.key === ' ') { e.preventDefault(); if (player.paused) player.play().catch(() => {}); else player.pause(); }
  else if (e.key === 'ArrowUp' || e.key === 'a' || e.key === 'A') { e.preventDefault(); stepItem(-1); }
  else if (e.key === 'ArrowDown' || e.key === 'd' || e.key === 'D') { e.preventDefault(); stepItem(1); }
  else if (e.key === ',') { e.preventDefault(); player.pause(); player.currentTime = Math.max(0, player.currentTime - 1 / 60); }
  else if (e.key === '.') { e.preventDefault(); player.pause(); player.currentTime = Math.min(player.duration || 0, player.currentTime + 1 / 60); }
});

refreshList();
</script>
</body>
</html>
"""


def make_handler(store: LabelStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            return  # 静默常规访问日志

        def _send_json(self, data: dict, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get('Content-Length') or 0)
            if length <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode('utf-8'))
            except ValueError:
                return {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ('/', '/index.html'):
                raw = HTML_PAGE.encode('utf-8')
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == '/api/items':
                self._send_json({
                    'items': store.list_items(),
                    'db_path': str(store.db_path),
                })
                return

            if parsed.path == '/video':
                qs = parse_qs(parsed.query)
                item_id = (qs.get('id') or [''])[0]
                vp = store.get_path(item_id)
                if vp is None or not vp.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, 'Video not found')
                    return
                self._serve_video_range(vp)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == '/api/pick_folder':
                paths = _pick_native_folder()
                res = store.add_paths(paths, recursive=True) if paths else {'added': 0, 'skipped': 0}
                self._send_json(res)
                return
            if parsed.path == '/api/pick_files':
                paths = _pick_native_files()
                res = store.add_paths(paths, recursive=False) if paths else {'added': 0, 'skipped': 0}
                self._send_json(res)
                return
            if parsed.path == '/api/add_paths':
                body = self._read_json()
                res = store.add_paths(list(body.get('paths') or []), recursive=True)
                self._send_json(res)
                return
            if parsed.path == '/api/label':
                body = self._read_json()
                item = store.update_item(
                    str(body.get('id') or ''),
                    label=body.get('label'),
                    note=body.get('note'),
                )
                self._send_json({'item': item})
                return
            if parsed.path == '/api/remove':
                body = self._read_json()
                ok = store.remove_item(str(body.get('id') or ''))
                self._send_json({'ok': ok})
                return
            if parsed.path == '/api/open_external':
                body = self._read_json()
                vp = store.get_path(str(body.get('id') or ''))
                if vp is not None and vp.is_file():
                    os.startfile(str(vp))  # type: ignore[attr-defined]
                    self._send_json({'ok': True})
                else:
                    self._send_json({'ok': False}, status=404)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def _serve_video_range(self, path: Path) -> None:
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            rng = self.headers.get('Range')
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if rng and rng.startswith('bytes='):
                part = rng[6:].split(',', 1)[0].strip()
                if '-' in part:
                    a, b = part.split('-', 1)
                    if a:
                        start = max(0, int(a))
                    if b:
                        end = min(size - 1, int(b))
                    elif not a:
                        start = max(0, size - int(b))
                    if start > end or start >= size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header('Content-Range', f'bytes */{size}')
                        self.end_headers()
                        return
                    status = HTTPStatus.PARTIAL_CONTENT

            length = end - start + 1
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()

            try:
                with path.open('rb') as handle:
                    handle.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = handle.read(min(1024 * 256, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('127.0.0.1', preferred))
            return preferred
        except OSError:
            s.bind(('127.0.0.1', 0))
            return int(s.getsockname()[1])


def main() -> int:
    ap = argparse.ArgumentParser(description='TensorRIFE 本地视频标注工作台')
    ap.add_argument('--db', type=Path, default=DEFAULT_DB, help='标注 JSON 落盘路径')
    ap.add_argument('--port', type=int, default=8765, help='本地端口（占用时自动换空闲端口）')
    ap.add_argument('--no-browser', action='store_true', help='仅启动服务，不自动打开浏览器')
    args = ap.parse_args()

    store = LabelStore(args.db)
    port = _free_port(args.port)
    server = ThreadingHTTPServer(('127.0.0.1', port), make_handler(store))
    url = f'http://127.0.0.1:{port}/'
    print(f'TensorRIFE 视频标注工作台已启动: {url}', flush=True)
    print(f'标注文件实时保存至: {args.db}', flush=True)
    print('按 Ctrl+C 退出服务。', flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止标注服务。')
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
