"""量化 Python 在零拷贝管线里到底占多少时间。

思路：把引擎当成同进程模块跑，取三组数：
  wall      —— 真实墙钟（GPU 全速跑完的时间）
  process   —— 全进程 CPU（含 NVDEC 解码线程、NVENC 内部线程）
  thread    —— 主线程 CPU（= Python 解释器真正在干活的时间）
如果 主线程 CPU / wall 很小，说明主线程大部分时间阻塞在 GPU 上，
那这道管线就不是 Python 受限，换 C++/Rust 也省不出多少。
"""
from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ENGINE = PROJECT / 'engine' / 'interp.py'


def run(source: str, output: str, frames: int, extra: list[str]) -> dict:
    Path(output).unlink(missing_ok=True)
    argv = [str(ENGINE), '--input', source, '--output', output,
            '--match-source', '--auto-schedule', '--progress',
            '--max-frames', str(frames)] + extra
    saved = sys.argv
    sys.argv = argv
    wall0, cpu0, thr0 = time.perf_counter(), time.process_time(), time.thread_time()
    try:
        runpy.run_path(str(ENGINE), run_name='__main__')
    finally:
        wall = time.perf_counter() - wall0
        cpu = time.process_time() - cpu0
        thr = time.thread_time() - thr0
        sys.argv = saved
    return {'wall': wall, 'cpu': cpu, 'thread': thr, 'frames': frames}


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        print('用法: bench_ratio.py <源视频> <输出.mp4> [帧数]')
        return 2
    source, output = sys.argv[1], sys.argv[2]
    frames = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    result = run(source, output, frames, sys.argv[4:])
    f = result['frames']
    print('=' * 58)
    print(f'帧数        {f}')
    print(f'墙钟        {result["wall"]:8.3f} s   {result["wall"] / f * 1000:7.2f} ms/帧')
    print(f'全进程 CPU  {result["cpu"]:8.3f} s   {result["cpu"] / f * 1000:7.2f} ms/帧')
    print(f'主线程 CPU  {result["thread"]:8.3f} s   {result["thread"] / f * 1000:7.2f} ms/帧')
    share = result['thread'] / result['wall'] * 100 if result['wall'] else 0
    print(f'主线程占比  {share:6.1f}%   → 纯 Python 上限收益 ≈ '
          f'{result["thread"]:.2f}s（{share:.0f}% 的墙钟时间）')
    print('=' * 58)
    return 0


if __name__ == '__main__':
    sys.exit(main())
