"""Experimental zero-copy NVDEC -> TensorRT RIFE -> NVENC pipeline.

Video frames stay in CUDA device memory from NVDEC through RIFE input packing,
TensorRT inference, color conversion and NVENC. Only compressed packets return
to host memory for muxing.

Default mode decodes RGBP 8-bit and encodes H.264 NV12. With --match-source the
decoder uses NATIVE output (NV12 for 8-bit, P016 for 10-bit); original frames go
straight to NVENC and only interpolated frames take the YUV->RGB->YUV path. The
source codec, bit depth, matrix and range are then preserved.

Prototype scope: SDR, constant-frame-rate input, 2x interpolation. No host-frame
fallback exists.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

PROJECT = Path(__file__).resolve().parents[1]          # D:\VSCODE\TensorRIFE
DEFAULT_ASSETS = PROJECT / 'assets'


# GUI 用 pythonw 启动，没有控制台；子进程是 console 程序，
# 不加这个标志就会弹出一个黑窗（一闪而过）。
_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def _load_config():
    path = PROJECT / 'config.json'
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


_CONFIG = _load_config()
# 只读素材（CUDA runtime / TensorRT DLL / RIFE onnx / 预编译 cubin）可以在别处，
# 但凡是需要写的东西（TensorRT engine 缓存、CuPy JIT 缓存）一律落在本项目里。
ASSETS = Path(os.environ.get('TENSORRIFE_ASSETS')
              or _CONFIG.get('assets_root') or DEFAULT_ASSETS).resolve()
CACHE = Path(os.environ.get('TENSORRIFE_CACHE') or PROJECT / 'cache').resolve()
CUDA13 = ASSETS / 'runtime' / 'cuda13'
TRT_DLLS = ASSETS / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'vsmlrt-cuda'
LOCAL_KERNELS = CACHE / 'zero_copy' / 'kernels.cubin'
ASSET_KERNELS = ASSETS / 'runtime' / 'zero_copy' / 'kernels.cubin'
KERNELS = LOCAL_KERNELS
ENGINE_DIR = CACHE / 'zero_copy'
# trtexec 在这台机器上只能在 D:\VSCODE\TensorRT 下创建文件，见 ensure_engine 注释
_staging = (os.environ.get('TENSORRIFE_ENGINE_STAGING')
            or _CONFIG.get('engine_staging_dir') or '')
ENGINE_STAGING = Path(_staging) if str(_staging).strip() else None
PREFER_STAGING = bool(_CONFIG.get('engine_prefer_staging')
                      or os.environ.get('TENSORRIFE_PREFER_STAGING'))
ROOT = ASSETS                       # 兼容原有代码里对 ROOT 的引用

# 引擎脚本是直接 `python engine/interp.py` 跑的，项目根不在 sys.path 上，
# 这里补一次，好让时间轴公式复用 app/domain/timeline.py（唯一实现）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from tensorrife import config as _tr_config  # noqa: E402
from tensorrife.domain import timeline  # noqa: E402
from tensorrife.adapters import gimm as gimm_adapter  # noqa: E402

import numpy as np

cp = None
rt = None
nvc = None
trt = None
_GPU_LIBS_LOADED = False


def _ensure_gpu_libs():
    """按需加载 CUDA / CuPy / PyNvVideoCodec / TensorRT（避免纯数学/调度表导入触发 GPU DLL 加载）。"""
    global cp, rt, nvc, trt, _GPU_LIBS_LOADED
    if _GPU_LIBS_LOADED:
        return
    os.environ['CUDA_PATH'] = str(CUDA13)
    os.environ['PATH'] = os.pathsep.join([
        str(CUDA13 / 'bin'), str(TRT_DLLS), os.environ.get('PATH', '')])
    os.environ['CUPY_CACHE_DIR'] = str(CACHE / 'cupy')
    for directory in (CUDA13 / 'bin', TRT_DLLS):
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(str(directory))
    import cupy as _cp
    from cuda.bindings import runtime as _rt
    import PyNvVideoCodec as _nvc
    import tensorrt_bindings as _trt
    cp = _cp
    rt = _rt
    nvc = _nvc
    trt = _trt
    _GPU_LIBS_LOADED = True


warnings.filterwarnings(
    'ignore', message='ExternalStream is deprecated.*', category=DeprecationWarning)

MODEL_FILES = {
    '4.17_lite': ROOT / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'models' / 'rife' / 'rife_v4.17_lite.onnx',
    '4.22_lite': ROOT / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'models' / 'rife' / 'rife_v4.22_lite.onnx',
    '4.26_heavy': ROOT / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'models' / 'rife' / 'rife_v4.26_heavy.onnx',
}
# 动态引擎的形状范围（H, W 的 min / max），两边都会按模型 modulo 对齐
DYN_MIN_HW = (192, 320)
DYN_MAX_HW = (2304, 4096)
# 动态引擎统一用 1080p 当 opt 点：这样一份引擎能服务所有分辨率，
# 不用每遇到一个新分辨率就重建（代价是 1440p/4K 偏离 opt，慢 8~12%）
DYN_OPT_HW = (1088, 1920)

MODEL_MODULO = dict(_tr_config.MODEL_MODULO)
GIMM_MODELS = _tr_config.GIMM_MODELS
ALL_MODELS = tuple(MODEL_FILES) + GIMM_MODELS + ('hybrid',)
TRTEXEC = ROOT / 'runtime' / 'vapoursynth' / 'vs-plugins' / 'vsmlrt-cuda' / 'trtexec.exe'
NVCC = Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe')
VCVARS = Path(r'E:\MSVC\Product\VC\Auxiliary\Build\vcvars64.bat')


def report_progress(phase, **details):
    print('RIFE_PROGRESS ' + json.dumps({'phase': phase, **details}), flush=True)


def check(result, name):
    if isinstance(result, tuple):
        error = result[0]
        if int(error) != 0:
            raise RuntimeError(f'{name} failed: {error}')
        return result[1] if len(result) > 1 else None
    if int(result) != 0:
        raise RuntimeError(f'{name} failed: {result}')
    return None


def ensure_kernels():
    global KERNELS
    _ensure_gpu_libs()
    source = Path(__file__).resolve().parent / 'zero_copy_kernels.cu'
    src_mtime = source.stat().st_mtime if source.is_file() else 0.0
    if LOCAL_KERNELS.exists() and (not src_mtime
                                   or LOCAL_KERNELS.stat().st_mtime >= src_mtime):
        KERNELS = LOCAL_KERNELS
        return
    if os.environ.get('TENSORRIFE_NO_BUILD'):
        KERNELS = LOCAL_KERNELS if LOCAL_KERNELS.exists() else ASSET_KERNELS
        return
    if not NVCC.is_file() or not VCVARS.is_file():
        if LOCAL_KERNELS.exists():
            KERNELS = LOCAL_KERNELS
            return
        if ASSET_KERNELS.exists():
            KERNELS = ASSET_KERNELS
            return
        raise RuntimeError(
            f'找不到 CUDA 12.8 nvcc 或 MSVC vcvars64.bat，且预编译 kernels.cubin 缺失：{LOCAL_KERNELS}')
    LOCAL_KERNELS.parent.mkdir(parents=True, exist_ok=True)
    command = (
        f'call "{VCVARS}" -vcvars_ver=14.44 >nul && '
        f'"{NVCC}" -O3 -allow-unsupported-compiler '
        f'-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH '
        f'-D_ENABLE_EXTENDED_ALIGNED_STORAGE -std=c++17 '
        f'-cubin -arch=sm_120 -o "{LOCAL_KERNELS}" "{source}"')
    subprocess.run(command, shell=True, check=True, creationflags=_NO_WINDOW)
    KERNELS = LOCAL_KERNELS


def _trtexec_log_tail(path, count=12):
    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return ''
    interesting = [line for line in lines
                   if '[E]' in line or 'Cannot write' in line or 'Failed to lock' in line]
    return '\n'.join((interesting or lines)[-count:])


def dynamic_engine_name(model, width=None, height_padded=None):
    """动态引擎一个模型一份，和分辨率无关。"""
    return f'rife_{model}_dyn.engine'


def dynamic_shape_profiles(model, width, height_padded):
    """返回 (min, opt, max) 三组 (H, W)：opt 固定在 1080p，范围覆盖当前分辨率。"""
    modulo = MODEL_MODULO.get(model, 64)

    def align(value):
        return max(modulo, int(round(value / modulo)) * modulo)

    cur_h, cur_w = align(height_padded), align(width)
    opt_h, opt_w = align(DYN_OPT_HW[0]), align(DYN_OPT_HW[1])
    min_h = min(align(DYN_MIN_HW[0]), cur_h, opt_h)
    min_w = min(align(DYN_MIN_HW[1]), cur_w, opt_w)
    max_h = max(align(DYN_MAX_HW[0]), cur_h, opt_h)
    max_w = max(align(DYN_MAX_HW[1]), cur_w, opt_w)
    return (min_h, min_w), (opt_h, opt_w), (max_h, max_w)


def _build_engine(model, width, height_padded, target, dynamic=False):
    """在 target 目录里跑 trtexec。返回 (成功?, 日志路径)。"""
    name = (dynamic_engine_name(model, width, height_padded) if dynamic
            else f'rife_{model}_{width}x{height_padded}.engine')
    engine = target / name
    # timing cache 是所有 shape 共用的：per-shape 那份几乎永远命中不了
    # （tactic 搜索是按 layer+shape 记的，新 shape 就是新条目），
    # 而共用一份能跨 shape 复用卷积的算法选择。
    timing_cache = target / '_timing.cache'
    onnx = MODEL_FILES[model]
    workspace = 4096 if 'heavy' in model else 2048
    command = [
        str(TRTEXEC), f'--onnx={onnx}', f'--saveEngine={engine}',
        f'--timingCacheFile={timing_cache}',
        ('--fp16' if not dynamic else '--fp16'),
        f'--memPoolSize=workspace:{workspace}',
        '--tacticSources=-CUBLAS,-CUBLAS_LT,-CUDNN,+EDGE_MASK_CONVOLUTIONS,+JIT_CONVOLUTIONS',
        '--skipInference', '--noTF32',
        '--inputIOFormats=fp32:chw', '--outputIOFormats=fp32:chw',
        '--builderOptimizationLevel=3',
    ]
    if dynamic:
        (min_h, min_w), (opt_h, opt_w), (max_h, max_w) = dynamic_shape_profiles(
            model, width, height_padded)
        command += [f'--minShapes=input:1x11x{min_h}x{min_w}',
                    f'--optShapes=input:1x11x{opt_h}x{opt_w}',
                    f'--maxShapes=input:1x11x{max_h}x{max_w}']
    else:
        # width is already padded here
        command.append(f'--shapes=input:1x11x{height_padded}x{width}')
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    # 日志写到本项目的缓存目录（python 写这里没问题），引擎写到 target
    log_path = ENGINE_DIR / (engine.name + '.build.log')
    print('Building TensorRT engine:', engine, flush=True)
    started = time.perf_counter()
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
    wall = time.perf_counter() - started
    ok = process.returncode == 0 and engine.is_file() and engine.stat().st_size > 1024
    if ok:
        # trtexec 自报的耗时只算"引擎生成"，不含它自己的启动与 ONNX 解析，
        # 实测比实际耗时少约 23 s。这里记下**用户实际等待的时间**，
        # 供 tensorrife/adapters/engines.py 做精确预测。
        try:
            stats = ENGINE_DIR / (engine.name + '.build.time')
            stats.write_text(json.dumps({
                'model': model, 'width': width, 'height': height_padded,
                'dynamic': bool(dynamic), 'wall_seconds': round(wall, 2),
            }, ensure_ascii=False), encoding='utf-8')
        except OSError:
            pass
    return ok, log_path, engine


def ensure_engine(model, width, height_padded, dynamic=False):
    engine = ENGINE_DIR / (dynamic_engine_name(model, width, height_padded)
                           if dynamic
                           else f'rife_{model}_{width}x{height_padded}.engine')
    if engine.is_file() and engine.stat().st_size > 1024:
        return engine
    if not MODEL_FILES[model].is_file():
        raise RuntimeError(f'RIFE model not found: {MODEL_FILES[model]}')
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)

    # trtexec 某些机器上只能在个别目录里创建文件（实测：本机只允许
    # D:\VSCODE\TensorRT 下写，别处一律 "Cannot write to FileStreamWriter"，
    # 而 python/cmd/robocopy 写同一目录都正常，所以不是 ACL 问题，
    # 是 trtexec 被某种文件系统拦截挡住了）。ENGINE_STAGING 就是那个能写的目录：
    # 在那儿构建好再搬回本项目缓存，对外仍然只有 ENGINE_DIR 一个真实来源。
    order = [ENGINE_DIR]
    if ENGINE_STAGING and ENGINE_STAGING != ENGINE_DIR:
        order = ([ENGINE_STAGING, ENGINE_DIR] if PREFER_STAGING
                 else [ENGINE_DIR, ENGINE_STAGING])
    for target in order:
        if target != ENGINE_DIR:
            staged = target / engine.name
            if staged.is_file() and staged.stat().st_size > 1024:
                print(f'Reusing engine from staging dir: {staged}', flush=True)
                shutil.copy2(staged, engine)
                return engine
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f'Skipping {target}: {exc}', flush=True)
            continue
        ok, log_path, built = _build_engine(model, width, height_padded, target,
                                            dynamic=dynamic)
        if ok:
            if built != engine:
                shutil.copy2(built, engine)
                print(f'Engine built in staging dir and copied back: {engine}',
                      flush=True)
                try:
                    built.unlink()          # staging 只是中转，不留第二份
                except OSError:
                    pass
            return engine
        print(f'trtexec write/ build failed in {target}', flush=True)
        tail = _trtexec_log_tail(log_path)
        if target == order[-1] or 'Cannot write' not in tail:
            raise RuntimeError(
                f'TensorRT 引擎构建失败（目标目录 {target}）\n'
                f'日志: {log_path}\n{tail}')
        print('换到备用目录重试 …', flush=True)
    raise RuntimeError(f'Engine build failed; see {ENGINE_DIR}')


def probe_source(path):
    """Read the source codec, bit depth, matrix and range with ffprobe."""
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise RuntimeError('ffprobe not found on PATH')
    output = subprocess.check_output([
        ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries',
        'stream=codec_name,pix_fmt,color_range,color_space,'
        'color_transfer,color_primaries',
        '-of', 'json', str(path)], text=True, encoding='utf-8',
        creationflags=_NO_WINDOW)
    stream = json.loads(output)['streams'][0]
    pix_fmt = str(stream.get('pix_fmt') or '')
    bit_depth = 10 if ('10' in pix_fmt or 'p010' in pix_fmt) else (
        12 if '12' in pix_fmt else 8)
    space = str(stream.get('color_space') or 'unknown').lower()
    if space in ('bt470bg', 'smpte170m'):
        kr, kb, matrix = 0.299, 0.114, space
    elif space in ('bt2020nc', 'bt2020c'):
        kr, kb, matrix = 0.2627, 0.0593, 'bt2020nc'
    else:
        kr, kb, matrix = 0.2126, 0.0722, 'bt709'
    primaries = str(stream.get('color_primaries') or 'bt709').lower()
    transfer = str(stream.get('color_transfer') or 'bt709').lower()
    if primaries in ('unknown', 'unspecified', 'reserved'):
        primaries = 'bt709'
    if transfer in ('unknown', 'unspecified', 'reserved'):
        transfer = 'bt709'
    video_range = str(stream.get('color_range') or 'tv').lower()
    return {
        'codec': str(stream.get('codec_name') or 'h264').lower(),
        'pix_fmt': pix_fmt,
        'bit_depth': bit_depth,
        'kr': kr,
        'kb': kb,
        'matrix': matrix,
        'primaries': primaries,
        'transfer': transfer,
        'full_range': video_range in ('pc', 'jpeg'),
        'range': 'pc' if video_range in ('pc', 'jpeg') else 'tv',
    }


def encoder_plan(info):
    """Pick an NVENC codec and input format that keeps the source format."""
    codec = info['codec']
    bit_depth = info['bit_depth']
    if codec not in ('h264', 'hevc', 'av1'):
        codec = 'h264'
    if bit_depth >= 10:
        if codec == 'h264':
            codec = 'hevc'
        caps = nvc.GetEncoderCaps(0, codec)
        if not caps.get('support_10bit_encode'):
            codec = 'hevc'
        return codec, 'P010'
    if codec == 'av1' and bit_depth >= 10:
        caps = nvc.GetEncoderCaps(0, codec)
        if not caps.get('support_10bit_encode'):
            codec = 'hevc'
    return codec, 'NV12'


def color_bsf(codec, info):
    """Return the bitstream filter that writes the source VUI tags."""
    primaries = {
        'bt709': 1, 'bt470bg': 5, 'smpte170m': 6, 'bt2020': 9,
    }.get(info['primaries'], 1)
    transfer = {
        'bt709': 1, 'smpte170m': 6, 'bt2020-10': 14,
        'smpte2084': 16, 'arib-std-b67': 18,
    }.get(info['transfer'], 1)
    matrix = {
        'bt709': 1, 'bt470bg': 5, 'smpte170m': 6, 'bt2020nc': 9,
    }.get(info['matrix'], 1)
    if codec == 'h264':
        return (f'h264_metadata=colour_primaries={primaries}:'
                f'transfer_characteristics={transfer}:'
                f'matrix_coefficients={matrix}:'
                f'video_full_range_flag={1 if info["full_range"] else 0}')
    if codec == 'hevc':
        return (f'hevc_metadata=colour_primaries={primaries}:'
                f'transfer_characteristics={transfer}:'
                f'matrix_coefficients={matrix}:'
                f'video_full_range_flag={1 if info["full_range"] else 0}')
    if codec == 'av1':
        return (f'av1_metadata=color_primaries={primaries}:'
                f'transfer_characteristics={transfer}:'
                f'matrix_coefficients={matrix}:'
                f'color_range={info["range"]}')
    return None


class CAIPlane:
    def __init__(self, shape, strides, ptr, typestr='|u1'):
        self.__cuda_array_interface__ = {
            'shape': tuple(shape), 'strides': tuple(strides),
            'typestr': typestr, 'data': (int(ptr), False), 'version': 3,
        }


class EncoderFrame:
    def __init__(self, buffer, width, height):
        self.buffer = buffer
        ptr = int(buffer.data.ptr)
        self.planes = [
            CAIPlane((height, width, 1), (width, 1, 1), ptr),
            CAIPlane((height // 2, width // 2, 2), (width, 2, 1), ptr + width * height),
        ]

    def cuda(self):
        return self.planes


class NativeFrame:
    """Wrap an NVDEC NV12/P016 surface for NVENC without copying or conversion."""

    def __init__(self, views, width, height, fmt):
        y = views[0].__cuda_array_interface__
        uv = views[1].__cuda_array_interface__
        y_pitch = int(y['strides'][0])
        uv_pitch = int(uv['strides'][0])
        y_ptr = int(y['data'][0])
        uv_ptr = int(uv['data'][0])
        if fmt == 'P010':
            self.planes = [
                CAIPlane((height, width, 1), (2 * y_pitch, 2, 1), y_ptr, '|u2'),
                CAIPlane((height // 2, width // 2, 2), (2 * uv_pitch, 2, 1),
                         uv_ptr, '|u2'),
            ]
        else:
            self.planes = [
                CAIPlane((height, width, 1), (y_pitch, 1, 1), y_ptr),
                CAIPlane((height // 2, width // 2, 2), (uv_pitch, 2, 1), uv_ptr),
            ]

    def cuda(self):
        return self.planes


class P010Frame:
    """Wrap an RGB->P010 middle buffer for NVENC."""

    def __init__(self, buffer, width, height):
        ptr = int(buffer.data.ptr)
        self.planes = [
            CAIPlane((height, width, 1), (2 * width, 2, 1), ptr, '|u2'),
            CAIPlane((height // 2, width // 2, 2), (2 * width, 2, 1),
                     ptr + 2 * width * height, '|u2'),
        ]

    def cuda(self):
        return self.planes


def cupy_plane(view, owner):
    cai = view.__cuda_array_interface__
    shape = tuple(cai['shape'])
    strides = tuple(cai.get('strides') or (
        np.prod(shape[1:], dtype=np.int64), 1))
    itemsize = np.dtype(cai['typestr']).itemsize
    size = sum((dim - 1) * stride for dim, stride in zip(shape, strides)) + itemsize
    memory = cp.cuda.UnownedMemory(int(cai['data'][0]), int(size), owner)
    pointer = cp.cuda.MemoryPointer(memory, 0)
    return cp.ndarray(shape, dtype=cp.uint8, memptr=pointer, strides=strides)


def packets_to_bytes(packets):
    if not packets:
        return b''
    if isinstance(packets, dict):
        packets = [packets]
    return b''.join(bytes(packet['data']) for packet in packets)


def mux_native(input_path, bitstream_path, output_path, fps, codec, info):
    """Mux a source-matched raw bitstream and copy the source color metadata."""
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg not found on PATH')
    raw_format = {'h264': 'h264', 'hevc': 'hevc', 'av1': 'obu'}[codec]
    command = [
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
        '-fflags', '+genpts', '-r', str(fps),
        '-f', raw_format, '-i', str(bitstream_path),
        '-i', str(input_path),
        '-map', '0:v:0', '-map', '1:a?',
        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
    ]
    if codec == 'hevc':
        command += ['-tag:v', 'hvc1']
    elif codec == 'av1':
        command += ['-tag:v', 'av01']
    bsf = color_bsf(codec, info)
    if bsf:
        command += ['-bsf:v', bsf]
    command += [
        '-color_primaries', info['primaries'],
        '-color_trc', info['transfer'],
        '-colorspace', info['matrix'],
        '-color_range', info['range'],
        '-movflags', '+faststart', str(output_path),
    ]
    subprocess.run(command, check=True, creationflags=_NO_WINDOW)


class FfmpegPipeEncoder:
    """将 GPU 上的 NV12/P010 帧经紧凑拷贝实时送入 ffmpeg（支持 libx264 / libx265 / libsvtav1）。"""

    def __init__(self, width, height, fmt, fps, encoder_name, cq,
                 source_path, output_path, info, stream_ptr):
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('ffmpeg not found on PATH')
        self.width = int(width)
        self.height = int(height)
        self.fmt = fmt
        self.item = 2 if fmt == 'P010' else 1
        self.stream_ptr = stream_ptr
        self.y_row = self.width * self.item
        self.y_bytes = self.y_row * self.height
        self.uv_bytes = self.y_row * (self.height // 2)
        self.host_buf = np.empty(self.y_bytes + self.uv_bytes, dtype=np.uint8)

        in_pix = 'p010le' if fmt == 'P010' else 'nv12'
        out_pix = 'yuv420p10le' if fmt == 'P010' else 'yuv420p'
        cmd = [
            ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', in_pix,
            '-s', f'{self.width}x{self.height}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0',
            '-i', str(source_path),
            '-map', '0:v:0', '-map', '1:a?',
        ]
        if encoder_name == 'libx264':
            cmd += ['-c:v', 'libx264', '-preset', 'medium', '-crf', str(cq),
                    '-pix_fmt', out_pix]
        elif encoder_name == 'libx265':
            cmd += ['-c:v', 'libx265', '-preset', 'medium', '-crf', str(cq),
                    '-pix_fmt', out_pix, '-tag:v', 'hvc1']
        elif encoder_name == 'libsvtav1':
            cmd += ['-c:v', 'libsvtav1', '-preset', '8', '-crf', str(cq),
                    '-pix_fmt', out_pix, '-tag:v', 'av01']
        else:
            raise ValueError(f'Unsupported CPU encoder: {encoder_name}')

        cmd += [
            '-c:a', 'aac', '-b:a', '192k',
            '-color_primaries', info['primaries'],
            '-color_trc', info['transfer'],
            '-colorspace', info['matrix'],
            '-color_range', info['range'],
            '-movflags', '+faststart',
            str(output_path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        self._closed = False

    def Encode(self, frame_obj):  # noqa: N802
        views = frame_obj.cuda()
        y_cai = views[0].__cuda_array_interface__
        uv_cai = views[1].__cuda_array_interface__
        y_ptr = int(y_cai['data'][0])
        uv_ptr = int(uv_cai['data'][0])
        y_stride_b = int(y_cai['strides'][0])
        uv_stride_b = int(uv_cai['strides'][0])
        # PyNvVideoCodec P016 strides[0] 为元素数，NativeFrame 已换算为字节，这里按最小值兜底
        if self.item == 2 and y_stride_b < self.y_row:
            y_stride_b *= 2
        if self.item == 2 and uv_stride_b < self.y_row:
            uv_stride_b *= 2
        d2h = rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
        base_ptr = int(self.host_buf.ctypes.data)
        check(rt.cudaMemcpy2DAsync(
            base_ptr, self.y_row, y_ptr, y_stride_b,
            self.y_row, self.height, d2h, self.stream_ptr), 'pipe copy y')
        check(rt.cudaMemcpy2DAsync(
            base_ptr + self.y_bytes, self.y_row, uv_ptr, uv_stride_b,
            self.y_row, self.height // 2, d2h, self.stream_ptr), 'pipe copy uv')
        check(rt.cudaStreamSynchronize(self.stream_ptr), 'pipe sync')
        self.proc.stdin.write(self.host_buf.tobytes())
        return b''

    def EndEncode(self):  # noqa: N802
        if self._closed:
            return b''
        self._closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        stderr = b''
        if self.proc.stderr:
            stderr = self.proc.stderr.read()
        rc = self.proc.wait()
        if rc != 0:
            msg = stderr.decode('utf-8', 'replace').strip()
            raise RuntimeError(f'ffmpeg CPU 编码失败 (exit={rc}): {msg}')
        return b''


def run_native(args):
    """Zero-copy path that keeps the source codec, bit depth and color tags."""
    source = args.input.resolve()
    target = args.output.resolve()
    if not source.is_file():
        raise ValueError(f'Input does not exist: {source}')
    if target.exists():
        raise ValueError(f'Output already exists: {target}')
    if target.suffix.lower() != '.mp4':
        raise ValueError('Prototype output must be .mp4')
    ensure_kernels()

    metadata_probe = nvc.SimpleDecoder(
        str(source), gpu_id=0, use_device_memory=True,
        output_color_type=nvc.OutputColorType.NATIVE)
    metadata = metadata_probe.get_stream_metadata()
    del metadata_probe
    width, height = int(metadata.width), int(metadata.height)
    fps = float(metadata.average_fps)
    if width < 160 or height < 64 or width % 2 or height % 2:
        raise ValueError(f'Unsupported frame size for prototype: {width}x{height}')
    info = probe_source(source)
    _src_codec, dec_fmt = encoder_plan(info)
    enc_choice = str(getattr(args, 'encoder', 'hevc_nvenc') or 'hevc_nvenc')
    is_cpu_encoder = enc_choice in ('libx264', 'libx265', 'libsvtav1')
    enc_fmt = dec_fmt
    if enc_choice in ('hevc_nvenc', 'av1_nvenc'):
        codec = 'av1' if enc_choice == 'av1_nvenc' else 'hevc'
        caps = nvc.GetEncoderCaps(0, codec)
        if caps.get('support_10bit_encode'):
            enc_fmt = 'P010'
        elif enc_choice == 'av1_nvenc' and dec_fmt == 'P010':
            codec = 'hevc'
            enc_choice = 'hevc_nvenc'
            enc_fmt = 'P010' if nvc.GetEncoderCaps(0, 'hevc').get('support_10bit_encode') else dec_fmt
        else:
            print(f'[Encoder] GPU 不支持 {enc_choice} 10-bit，回退至 8-bit NV12', flush=True)
    elif is_cpu_encoder:
        codec = {'libx264': 'h264', 'libx265': 'hevc', 'libsvtav1': 'av1'}[enc_choice]
    else:
        codec = _src_codec
        enc_choice = 'av1_nvenc' if codec == 'av1' else 'hevc_nvenc'
        if nvc.GetEncoderCaps(0, codec).get('support_10bit_encode'):
            enc_fmt = 'P010'
    upconvert_nv12_to_p010 = (dec_fmt == 'NV12' and enc_fmt == 'P010')
    kr = np.float32(info['kr'])
    kb = np.float32(info['kb'])
    full_range = 1 if info['full_range'] else 0

    is_gimm_only = args.model in GIMM_MODELS
    is_hybrid = (args.model == 'hybrid')
    need_rife = not is_gimm_only
    need_gimm = is_gimm_only or is_hybrid
    rife_model = (
        getattr(args, 'hybrid_rife', '4.22_lite') if is_hybrid
        else (args.model if need_rife else None)
    )
    if rife_model is not None and rife_model not in MODEL_FILES:
        rife_model = '4.22_lite'
    req_gimm_profile = (
        ('quality' if args.model == 'gimm_quality' else 'fast') if is_gimm_only
        else (getattr(args, 'hybrid_gimm', 'fast') if is_hybrid else None)
    )
    hybrid_flow_thr = max(0.005, float(getattr(args, 'hybrid_flow_thr', 0.036)))
    hybrid_pad = max(0, int(getattr(args, 'hybrid_pad', 1)))

    modulo = max(32, MODEL_MODULO[rife_model]) if rife_model else 32
    padded_width = (width + modulo - 1) // modulo * modulo
    padded_height = (height + modulo - 1) // modulo * modulo

    eff_gimm_profile = None
    if need_gimm:
        eff_gimm_profile = gimm_adapter.effective_profile(
            req_gimm_profile or 'fast', padded_width, padded_height)
        if req_gimm_profile == 'quality' and eff_gimm_profile == 'fast':
            print(f'[GIMM] 输入分辨率 {width}×{height} 低于 960×544，'
                  f'自动降档为 Fast (480×272) 以满足 ds <= 1.0', flush=True)
    # 目标帧率：把"源帧 i 落在输出的第几个槽位"定成 slot(i)，
    # 每个间隙要插多少帧就变成 slot(b) - slot(a) - 1，天然支持任意倍率
    # （含 2.4× 这种非整数倍），总帧数也不会漂移。
    target_fps = float(args.target_fps) if getattr(args, 'target_fps', None) else 0.0
    if target_fps and target_fps < fps - 1e-6:
        raise ValueError(
            f'目标帧率 {target_fps:g} 低于源帧率 {fps:g}：这条管线只做插帧，不做抽帧')
    schedule_mode = bool(getattr(args, 'schedule', None))
    dedupe = bool(getattr(args, 'auto_schedule', False))
    # 转场检测和"跳过重复帧"是两件事：经典模式和调度表模式同样需要全分辨率转场冻结与静止跳过
    scene_detect = dedupe or schedule_mode or bool(getattr(args, 'scene_detect', False))
    if target_fps:
        ratio = target_fps / fps
    elif schedule_mode:
        ratio = 1.0            # 调度表的帧数已由表决定，倍率只在算 out_fps 时用
    elif dedupe:
        ratio = 1.0            # 自动调度且没给目标帧率：保持源帧率与时长
    else:
        ratio = 2.0            # 经典模式默认固定 2×

    def slot(index):
        return timeline.slot(index, ratio)

    out_fps = target_fps if target_fps else (fps if (schedule_mode or dedupe)
                                            else fps * 2)
    src_frames = int(metadata.num_frames)
    expected_frames = src_frames
    if target_fps and not schedule_mode:
        expected_frames = timeline.nominal_frames(src_frames, ratio)
    # 输出帧总数（含插入帧）：进度条的唯一口径
    out_frames = timeline.nominal_frames(src_frames, ratio) if src_frames else 0

    if args.progress:
        report_progress('source', current=0, total=out_frames,
                        width=width, height=height, fps_in=fps, fps_out=out_fps)
        report_progress('engine', streams=1)

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = context = None
    in_channels = 11 if need_rife else 6
    expected = (1, in_channels, padded_height, padded_width)
    output_shape = (1, 3, padded_height, padded_width)
    if need_rife:
        if args.engine:
            engine_path = args.engine.resolve()
        else:
            engine_path = ensure_engine(
                rife_model, padded_width, padded_height,
                dynamic=(getattr(args, 'engine_mode', 'static') == 'dynamic'))
        engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is None:
            raise RuntimeError(f'Failed to deserialize engine: {engine_path}')
        input_shape = tuple(engine.get_tensor_shape('input'))
        output_shape = tuple(engine.get_tensor_shape('output'))
        dynamic = any(d < 0 for d in input_shape)
        if not dynamic and input_shape != expected:
            raise RuntimeError(f'Engine input shape {input_shape} != expected {expected}')
        context = engine.create_execution_context()
        context.set_input_shape('input', expected)
        if dynamic:
            output_shape = tuple(context.get_tensor_shape('output'))
            if output_shape[0] < 0:
                raise RuntimeError(f'动态引擎输出形状未解析：{output_shape}')
            print(f'[engine] 动态形状引擎：输入 {expected} → 输出 {output_shape}', flush=True)

    stream_ptr = check(rt.cudaStreamCreate(), 'cudaStreamCreate')
    ext_stream = cp.cuda.ExternalStream(int(stream_ptr))
    cp.cuda.Device(0).use()
    input_tensor = cp.empty(expected, dtype=cp.float32)
    output_tensor = cp.empty(output_shape, dtype=cp.float32)
    plane = padded_height * padded_width
    if enc_fmt == 'P010':
        middle_buffer = cp.empty(width * height * 3 // 2, dtype=cp.uint16)
        middle_frame = P010Frame(middle_buffer, width, height)
    else:
        middle_buffer = cp.empty(width * height * 3 // 2, dtype=cp.uint8)
        middle_frame = EncoderFrame(middle_buffer, width, height)
    if upconvert_nv12_to_p010:
        orig_enc_buf = cp.empty(width * height * 3 // 2, dtype=cp.uint16)
        orig_enc_frame = P010Frame(orig_enc_buf, width, height)
    else:
        orig_enc_buf = None
        orig_enc_frame = None
    check(rt.cudaMemsetAsync(int(input_tensor.data.ptr), 0, input_tensor.nbytes,
                             stream_ptr), 'memset input')
    check(rt.cudaMemsetAsync(int(output_tensor.data.ptr), 0, output_tensor.nbytes,
                             stream_ptr), 'memset output')
    check(rt.cudaStreamSynchronize(stream_ptr), 'stream sync')

    module = cp.RawModule(path=str(KERNELS))
    gimm_pipe = None
    if need_gimm:
        from engine.gimm_trt import GimmTrtPipeline, ensure_gimm_engines
        gimm_paths = ensure_gimm_engines(
            eff_gimm_profile,
            engine_dir=ENGINE_DIR,
            staging_dir=ENGINE_STAGING,
            prefer_staging=PREFER_STAGING,
            trtexec=TRTEXEC,
        )
        gimm_pipe = GimmTrtPipeline(
            runtime, trt, cp, rt, check, module,
            h_pad=padded_height, w_pad=padded_width,
            profile=eff_gimm_profile, engine_paths=gimm_paths,
        )
        w_ds, h_ds = gimm_pipe.w_ds, gimm_pipe.h_ds
        if is_hybrid:
            print(f'[Hybrid] RIFE={rife_model} + GIMM-VFI-R-P({eff_gimm_profile} {w_ds}×{h_ds}) '
                  f'flow_thr={hybrid_flow_thr * 100:.1f}% pad=±{hybrid_pad}', flush=True)
        else:
            print(f'[GIMM] 纯 TensorRT FP16：profile={eff_gimm_profile} ({w_ds}×{h_ds}) '
                  f'输出对齐 {padded_width}×{padded_height}', flush=True)

    init_static = module.get_function('init_rife_static')
    set_timestep_kernel = module.get_function('set_timestep')
    # DRBA-PATCH 可选：逐像素 timestep（DRBA）
    drm_dir = getattr(args, 'drm_dir', None)
    drm_host = np.zeros(plane, np.float32) if drm_dir else None
    drm_used = 0
    drm_missing = 0

    def load_drm(frame_index):
        path = Path(drm_dir) / f'drm_{frame_index:06d}.npy'
        if not path.is_file():
            return None
        table = np.load(path)
        if table.shape != (padded_height, padded_width):
            raise RuntimeError(
                f'{path.name} 尺寸 {table.shape} 与补齐后的 '
                f'({padded_height}, {padded_width}) 不符；用 drba.py --pad 重新生成')
        # 方向标定（24→48 整数倍率，输出第 2i 帧就是源第 i 帧，索引不会错位）：
        # timestep=0 → 输出≈前一帧，timestep=1 → 输出≈后一帧，与 DRBA 原式一致
        # （drm→0 表示"贴住 I1 即前一帧"），所以这里**不做取反**。
        # 注：早先那版取反是基于一次错位的测量（23.9614fps 源、倍率 2.0032，
        # 输出帧号不等于 2i），已修正。
        return table.astype(np.float32).reshape(-1) / 255.0

    # ---- 零拷贝内联模式：光流引擎直接读 RIFE 输入张量的 ch0-2 / ch3-5 ----
    drba_on = bool(getattr(args, 'drba', False))
    if drba_on and is_gimm_only:
        raise RuntimeError('全量 GIMM-VFI-R-P 不支持 --drba 逐像素节奏保护，请改用 RIFE 或混合路由')
    drba_ctx = drba_flow_out = drba_prev_mag = drba_kernel = None
    drba_scale = drba_offset = None
    drba_first = True
    prev_gap_len = 1
    drba_ready = False
    if drba_on:
        if drm_dir:
            raise RuntimeError('--drba 与 --drm-dir 只能选一个')
        flow_path = Path(args.drba_engine).resolve()
        if not flow_path.is_file():
            raise RuntimeError(f'DRBA 光流引擎不存在：{flow_path}')
        _flow_engine = trt.Runtime(
            trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(flow_path.read_bytes())
        if _flow_engine is None:
            raise RuntimeError(f'光流引擎反序列化失败：{flow_path}')
        drba_ctx = _flow_engine.create_execution_context()
        drba_ctx.set_input_shape('frame_a', (1, 3, padded_height, padded_width))
        drba_ctx.set_input_shape('frame_b', (1, 3, padded_height, padded_width))
        _out_shape = tuple(drba_ctx.get_tensor_shape('flow'))
        if _out_shape[0] < 0:
            raise RuntimeError(f'光流输出形状未解析：{_out_shape}')
        # 关键：把 RIFE 输入张量里已经打包好的 prev/cur 直接当光流引擎的输入，零拷贝
        drba_ctx.set_tensor_address('frame_a', int(input_tensor.data.ptr))
        drba_ctx.set_tensor_address('frame_b', int(input_tensor.data.ptr) + 3 * plane * 4)
        drba_flow_out = cp.empty(_out_shape, dtype=cp.float32)
        drba_ctx.set_tensor_address('flow', int(drba_flow_out.data.ptr))
        drba_prev_mag = cp.zeros(plane, dtype=cp.float32)
        kernel_path = Path(getattr(args, 'drba_kernel', '') or
                           Path(__file__).resolve().parent.parent
                           / 'DRBA' / 'drba_kernel.cubin').resolve()
        if not kernel_path.is_file():
            raise RuntimeError(f'DRBA 内核不存在：{kernel_path}')
        _drba_module = cp.RawModule(path=str(kernel_path))
        drba_kernel = _drba_module.get_function('drm_timestep')
        drba_scale = _drba_module.get_function('drm_scale')
        drba_offset = _drba_module.get_function('drm_offset')
        print(f'[DRBA] 零拷贝模式：{flow_path.name} + {kernel_path.name}  '
              f'flow out={_out_shape}  '
              f'strength={float(getattr(args, "drba_strength", 1.0)):g}', flush=True)

    to_rgb_kernel = module.get_function(
        'p016_to_rgb_float' if dec_fmt == 'P010' else 'nv12_to_rgb_float')
    rgbf_to_output = module.get_function(
        'rgbf_to_p010' if enc_fmt == 'P010' else 'rgbf_to_nv12')
    nv12_to_p010_kernel = (
        module.get_function('nv12_to_p010') if upconvert_nv12_to_p010 else None
    )
    if need_rife:
        with ext_stream:
            init_static(((plane + 255) // 256,), (256,),
                        (input_tensor, padded_height, padded_width))
        check(rt.cudaStreamSynchronize(stream_ptr), 'init static')

    # 混合路由零拷贝在线 480x270 缩略图与 1 帧前瞻缓冲（严格双向 ±1 帧不跨转场迟滞，防解码池死锁）
    use_lookahead = is_hybrid and hybrid_pad > 0
    thumb_kernel = thumb_dev = dis_flow = None
    thumb_w = thumb_h = 0
    thumb_grid = (1, 1)
    pend_rgb0 = pend_rgb1 = pend_native_buf = pend_native_frame = None
    if is_hybrid:
        if width >= height:
            thumb_h = min(height, 270)
            thumb_w = max(64, min(640, int(round(thumb_h * width / max(1, height))) // 2 * 2))
        else:
            thumb_w = min(width, 270)
            thumb_h = max(64, min(640, int(round(thumb_w * height / max(1, width))) // 2 * 2))
        thumb_kernel = module.get_function('p010_y_to_u8' if dec_fmt == 'P010' else 'nv12_y_to_u8')
        thumb_dev = cp.empty((thumb_h, thumb_w), dtype=cp.uint8)
        thumb_grid = ((thumb_w + 15) // 16, (thumb_h + 15) // 16)
        if use_lookahead:
            pend_rgb0 = cp.empty((1, 3, padded_height, padded_width), dtype=cp.float32)
            pend_rgb1 = cp.empty((1, 3, padded_height, padded_width), dtype=cp.float32)
            if enc_fmt == 'P010':
                pend_native_buf = cp.empty(width * height * 3 // 2, dtype=cp.uint16)
                pend_native_frame = P010Frame(pend_native_buf, width, height)
            else:
                pend_native_buf = cp.empty(width * height * 3 // 2, dtype=cp.uint8)
                pend_native_frame = EncoderFrame(pend_native_buf, width, height)

    block_2d = (16, 16)
    grid_2d = ((width // 2 + 15) // 16, (height // 2 + 15) // 16)

    def sync():
        check(rt.cudaStreamSynchronize(stream_ptr), 'stream sync')

    def to_rgb_buf(dst_tensor, views, dst_offset):
        y = views[0].__cuda_array_interface__
        uv = views[1].__cuda_array_interface__
        y_pitch = int(y['strides'][0])
        uv_pitch = int(uv['strides'][0])
        with ext_stream:
            to_rgb_kernel(((plane + 255) // 256,), (256,),
                          (dst_tensor, int(y['data'][0]), int(uv['data'][0]),
                           width, height, padded_width, padded_height,
                           y_pitch, uv_pitch, kr, kb, full_range, dst_offset))

    def to_rgb(views, dst_offset):
        to_rgb_buf(input_tensor, views, dst_offset)

    def copy_native_to_buf(views, dst_buf):
        y = views[0].__cuda_array_interface__
        uv = views[1].__cuda_array_interface__
        if upconvert_nv12_to_p010:
            with ext_stream:
                nv12_to_p010_kernel(
                    grid_2d, block_2d,
                    (dst_buf, int(y['data'][0]), int(uv['data'][0]),
                     width, height, int(y['strides'][0]), int(uv['strides'][0]),
                     full_range))
            return
        item = 2 if dec_fmt == 'P010' else 1
        row_bytes = width * item
        d2d = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        check(rt.cudaMemcpy2DAsync(
            int(dst_buf.data.ptr), row_bytes,
            int(y['data'][0]), int(y['strides'][0]) * item,
            row_bytes, height, d2d, stream_ptr), 'copy native y')
        check(rt.cudaMemcpy2DAsync(
            int(dst_buf.data.ptr) + row_bytes * height, row_bytes,
            int(uv['data'][0]), int(uv['strides'][0]) * item,
            row_bytes, height // 2, d2d, stream_ptr), 'copy native uv')

    def prepare_native_frame(views):
        if upconvert_nv12_to_p010:
            copy_native_to_buf(views, orig_enc_buf)
            return orig_enc_frame
        return NativeFrame(views, width, height, dec_fmt)

    def extract_thumb(views):
        y = views[0].__cuda_array_interface__
        with ext_stream:
            thumb_kernel(thumb_grid, (16, 16),
                         (int(y['data'][0]), int(y['strides'][0]),
                          width, height, thumb_dev, thumb_w, thumb_h))
        sync()
        return thumb_dev.get()

    def online_dis_trigger(prev_thumb, cur_thumb):
        nonlocal dis_flow
        if prev_thumb is None or cur_thumb is None:
            return False
        if dis_flow is None:
            import cv2
            dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        flow = dis_flow.calc(prev_thumb, cur_thumb, None)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        p98_pct = float(np.percentile(mag, 98)) / float(max(1, min(thumb_w, thumb_h)))
        return p98_pct >= hybrid_flow_thr

    def middle_to_output():
        with ext_stream:
            rgbf_to_output(grid_2d, block_2d,
                           (middle_buffer, output_tensor, width, height,
                            padded_width, padded_height, kr, kb, full_range))

    def infer_rife():
        context.set_tensor_address('input', int(input_tensor.data.ptr))
        context.set_tensor_address('output', int(output_tensor.data.ptr))
        if not context.execute_async_v3(stream_handle=int(stream_ptr)):
            raise RuntimeError('TensorRT execute_async_v3 failed')

    bitrate = '120M' if enc_fmt == 'P010' else '80M'
    maxbitrate = '160M' if enc_fmt == 'P010' else '120M'
    if is_cpu_encoder:
        encoder = FfmpegPipeEncoder(
            width=width, height=height, fmt=enc_fmt, fps=out_fps,
            encoder_name=enc_choice, cq=args.cq,
            source_path=source, output_path=target, info=info,
            stream_ptr=stream_ptr)
        bitstream_path = target.with_name(target.stem + '.zero_copy.tmp')
        print(f'[Encoder] CPU {enc_choice} (crf={args.cq}, {8 if enc_fmt == "NV12" else 10}-bit)',
              flush=True)
    else:
        encoder = nvc.CreateEncoder(
            width=width, height=height, fmt=enc_fmt, usecpuinputbuffer=False,
            cudastream=int(stream_ptr), codec=codec, preset='P4',
            tuning_info='high_quality', rc='vbr', cq=args.cq,
            bitrate=bitrate, maxbitrate=maxbitrate,
            fps=round(out_fps), gop=max(1, round(out_fps * 2)), bf=0)
        bitstream_suffix = {'h264': 'h264', 'hevc': 'hevc', 'av1': 'av1'}[codec]
        bitstream_path = target.with_name(target.stem + '.zero_copy.' + bitstream_suffix)
        print(f'[Encoder] NVENC {enc_choice} (preset=P4, cq={args.cq}, '
              f'{8 if enc_fmt == "NV12" else 10}-bit)', flush=True)
    if bitstream_path.exists():
        try:
            bitstream_path.unlink()
            print('  clear stale temp bitstream', flush=True)
        except OSError:
            raise ValueError(f'Temporary bitstream stuck: {bitstream_path}')


    decoder = nvc.ThreadedDecoder(
        str(source), buffer_size=8, gpu_id=0, cuda_context=0,
        cuda_stream=int(stream_ptr), use_device_memory=True,
        output_color_type=nvc.OutputColorType.NATIVE, start_frame=0,
        need_scanned_stream_metadata=False)

    if args.max_frames:
        src_frames = (min(src_frames, args.max_frames) if src_frames
                      else args.max_frames)
        expected_frames = min(expected_frames, args.max_frames)
        out_frames = timeline.nominal_frames(src_frames, ratio)
    # 调度模式：按重复帧的实际位置决定每个间隙补几帧，输出精确落在原时间轴上
    keep_set = None
    insert_before = {}
    force_infer: set[int] = set()
    static_rows: set[int] = set()
    engine_route: dict[int, int] = {}
    if args.schedule:
        (keep_set, insert_before, sched_total,
         force_infer, static_rows, engine_route) = load_schedule(args.schedule)
        expected_frames = sched_total
        route_note = ''
        if is_hybrid and engine_route:
            g_cnt = sum(1 for v in engine_route.values() if v == 1)
            r_cnt = sum(1 for v in engine_route.values() if v == 2)
            v_cnt = sum(1 for v in engine_route.values() if v == 0)
            route_note = f', route(gimm={g_cnt}, rife={r_cnt}, verify={v_cnt})'
        print(f'Schedule: {len(keep_set)} keep + '
              f'{sum(insert_before.values())} insert = {sched_total} frames'
              + (f' (static spans={len(static_rows)}, force_infer={len(force_infer)}{route_note})'
                 if (static_rows or force_infer or route_note) else ''),
              flush=True)
        # 调度表的输出帧数由表决定；源帧数以表里最大保留帧为准
        out_frames = int(sched_total)
        src_frames = (max(keep_set) + 1) if keep_set else src_frames
    started = time.perf_counter()
    encoded_original = 0
    encoded_middle = 0
    scene_holds = 0
    rife_frames = 0
    gimm_frames = 0
    online_dis_calls = 0
    index = 0
    prev_keep = 0
    last_views = None
    have_prev = False
    succeeded = False

    # 帧间差检测：与分析阶段共用同一块全分辨率 32x32 分块统计核（y_tile_stats_*）。
    # 转场看 raw_y >= scene_thr；无调度表兜底的 --auto-schedule / --skip-static
    # 同时看去噪块差 box_y 与局部峰值 peak_tile，避免小图标变化被误跳过。
    auto = bool(getattr(args, 'auto_schedule', False))
    dup_thr = float(getattr(args, 'dup_threshold', 0.5))
    scene_thr = float(getattr(args, 'scene_threshold', 20.0))
    diff_kernel = diff_ref = diff_stats = None
    diff_grid = (1, 1)
    diff_block = (8, 8)
    pending = 0          # 丢重复帧时累计跳过数，用于 tail 对齐；重建初始化块时漏掉过一次
    skip_static = float(getattr(args, 'skip_static', 0.0) or 0.0)
    static_skipped = 0
    static_gap = False
    if skip_static > 0 and not scene_detect:
        print('[skip-static] 需要 --scene-detect 才能算帧间差，已忽略', flush=True)
        skip_static = 0.0
    have_ref = False
    if scene_detect:
        is_p010 = (dec_fmt == 'P010')
        diff_ref = cp.empty(width * height * (2 if is_p010 else 1), dtype=cp.uint8)
        diff_stats = cp.zeros(8, dtype=cp.uint64)
        diff_grid = ((width + 31) // 32, (height + 31) // 32)
        diff_kernel = module.get_function(
            'y_tile_stats_u16' if is_p010 else 'y_tile_stats_u8')
        mode_tag = 'Schedule' if schedule_mode else ('Auto schedule' if auto else 'Classic')
        print(f'{mode_tag}: '
              f'{"dup<" + format(dup_thr, "g") + " " if auto else ""}'
              f'scene>={scene_thr:g} ratio={ratio:g} '
              f'tiles={diff_grid[0]}x{diff_grid[1]}', flush=True)

    # ---- 性能剖析：同时记 CPU（thread_time）和墙钟，区分"在算"和"在等 GPU" ----
    prof_on = bool(getattr(args, 'profile_stages', False))
    prof = {}
    _mark = [time.thread_time(), time.perf_counter()]

    def tick(name):
        if not prof_on:
            return
        now_cpu, now_wall = time.thread_time(), time.perf_counter()
        slot = prof.setdefault(name, [0.0, 0.0, 0])
        slot[0] += now_cpu - _mark[0]
        slot[1] += now_wall - _mark[1]
        slot[2] += 1
        _mark[0], _mark[1] = now_cpu, now_wall

    # CUDA event 计时：把真正的 GPU 耗时和 CPU 侧的排队/等待分开。
    # （CUDA 的 stream sync 在驱动里自旋等待，用 thread_time 量到的是"自旋"，
    #   不是 Python 的开销，所以必须用事件才能看清瓶颈。）
    gpu_events = None
    gpu_ms = {}

    if prof_on:
        gpu_events = (check(rt.cudaEventCreate(), 'event create'),
                      check(rt.cudaEventCreate(), 'event create'))

    def gpu_begin():
        if gpu_events:
            check(rt.cudaEventRecord(gpu_events[0], stream_ptr), 'event record')

    def gpu_end(name):
        if not gpu_events:
            return
        check(rt.cudaEventRecord(gpu_events[1], stream_ptr), 'event record')
        check(rt.cudaEventSynchronize(gpu_events[1]), 'event sync')
        ms = check(rt.cudaEventElapsedTime(gpu_events[0], gpu_events[1]),
                   'event elapsed')
        slot = gpu_ms.setdefault(name, [0.0, 0])
        slot[0] += float(ms)
        slot[1] += 1

    ui_protect_mode = str(getattr(args, 'ui_protect', 'off') or 'off')
    ui_diff_thr = np.float32(max(1.0, float(getattr(args, 'ui_diff_thr', 8.0) or 8.0)))
    ui_boxes_raw: list[tuple[float, float, float, float]] = []
    if getattr(args, 'ui_boxes', None):
        for part in str(args.ui_boxes).split(';'):
            nums = [p.strip() for p in part.split(',') if p.strip()]
            if len(nums) == 4:
                try:
                    x0, y0, x1, y1 = (float(nums[0]), float(nums[1]),
                                      float(nums[2]), float(nums[3]))
                    if x1 < x0:
                        x0, x1 = x1, x0
                    if y1 < y0:
                        y0, y1 = y1, y0
                    if (x1 - x0) >= 0.005 and (y1 - y0) >= 0.005:
                        ui_boxes_raw.append((
                            max(0.0, x0) * width, max(0.0, y0) * height,
                            min(1.0, x1) * width, min(1.0, y1) * height,
                        ))
                except ValueError:
                    pass
    ui_protect_active = (
        keep_set is not None
        and (ui_protect_mode == 'auto'
             or (ui_protect_mode == 'boxes' and len(ui_boxes_raw) > 0))
    )
    ui_diff_kernel = ui_blend_kernel = None
    ui_mask_dev = ui_boxes_dev = None
    ui_n_boxes = 0
    ui_grid = ((width + 15) // 16, (height + 15) // 16)
    MAX_UI_DROPPED = 6
    cur_ui_pool: list = []
    pend_ui_pool: list = []
    cur_ui_drops: dict[int, int] = {}
    ui_applied_frames = 0
    if ui_protect_active:
        ui_diff_kernel = module.get_function('ui_diff_mask_f32')
        ui_blend_kernel = module.get_function('ui_dilate_blend_rgb_f32')
        ui_mask_dev = cp.empty(plane, dtype=cp.float32)
        if ui_protect_mode == 'boxes':
            ui_n_boxes = len(ui_boxes_raw)
            ui_boxes_dev = cp.asarray(
                np.array(ui_boxes_raw, dtype=np.float32).reshape(-1))
        else:
            ui_n_boxes = 0
            ui_boxes_dev = cp.asarray(np.zeros(4, dtype=np.float32))
        cur_ui_pool = [cp.empty(3 * plane, dtype=cp.float32) for _ in range(MAX_UI_DROPPED)]
        if use_lookahead:
            pend_ui_pool = [cp.empty(3 * plane, dtype=cp.float32) for _ in range(MAX_UI_DROPPED)]
        print(f'[UI Protect] mode={ui_protect_mode} boxes={ui_n_boxes} '
              f'diff_thr={float(ui_diff_thr):g}', flush=True)

    def apply_ui_protect(rgb0_ptr, out_ptr, prev_idx, cur_idx, alpha, drop_map):
        nonlocal ui_applied_frames
        if not ui_protect_active or not drop_map or cur_idx <= prev_idx + 1:
            return
        src_pos = prev_idx + (cur_idx - prev_idx) * float(alpha)
        src_i = int(round(src_pos))
        if abs(src_pos - src_i) > 0.06:
            return
        drop_ptr = drop_map.get(src_i)
        if drop_ptr is None:
            return
        with ext_stream:
            ui_diff_kernel(
                ui_grid, (16, 16),
                (int(rgb0_ptr), int(drop_ptr), int(ui_mask_dev.data.ptr),
                 np.int32(width), np.int32(height), np.int32(plane),
                 ui_diff_thr, int(ui_boxes_dev.data.ptr), np.int32(ui_n_boxes)))
            ui_blend_kernel(
                ui_grid, (16, 16),
                (int(ui_mask_dev.data.ptr), int(drop_ptr), int(out_ptr),
                 np.int32(width), np.int32(height), np.int32(plane),
                 np.int32(3)))
        ui_applied_frames += 1

    def emit_transition(bitstream, rgb0_ptr, rgb1_ptr, native_frame_obj,
                        h, is_cut_t, static_t, cur_idx, prev_idx, use_gimm,
                        rgb_already_in_input=False, ui_drop_map=None):
        nonlocal encoded_middle, encoded_original, static_skipped, scene_holds
        nonlocal rife_frames, gimm_frames, drba_first, prev_gap_len, drm_used, drm_missing

        d2d = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        rgb_bytes = 3 * plane * 4
        out_ptr = int(output_tensor.data.ptr)

        if h > 0:
            if static_t:
                sync()
                for _ in range(h):
                    bitstream.write(packets_to_bytes(encoder.Encode(native_frame_obj)))
                    tick('5_encode_mid')
                    encoded_middle += 1
                    static_skipped += 1
            elif is_cut_t:
                # 转场冻结：零 TRT 推理，直接把前一保留帧 RGB 拷入 output_tensor 转 YUV 编码 h 次
                check(rt.cudaMemcpyAsync(out_ptr, int(rgb0_ptr), rgb_bytes, d2d, stream_ptr),
                      'cut freeze copy')
                gpu_begin()
                middle_to_output()
                sync()
                gpu_end('A_yuvout')
                for _ in range(h):
                    bitstream.write(packets_to_bytes(encoder.Encode(middle_frame)))
                    tick('5_encode_mid')
                    encoded_middle += 1
                    scene_holds += 1
            elif use_gimm:
                gpu_begin()
                gimm_pipe.prepare_pair(rgb0_ptr, rgb1_ptr, stream_ptr, ext_stream)
                gpu_end('A_gimm_head')
                for k in range(1, h + 1):
                    alpha = timeline.timestep(k, h)
                    gpu_begin()
                    gimm_pipe.synthesize_at(
                        alpha, rgb0_ptr, rgb1_ptr, out_ptr, stream_ptr, ext_stream)
                    apply_ui_protect(rgb0_ptr, out_ptr, prev_idx, cur_idx, alpha, ui_drop_map)
                    gpu_end('A_infer_gimm')
                    gpu_begin()
                    middle_to_output()
                    sync()
                    gpu_end('A_yuvout')
                    tick('4_infer')
                    bitstream.write(packets_to_bytes(encoder.Encode(middle_frame)))
                    tick('5_encode_mid')
                    encoded_middle += 1
                    gimm_frames += 1
            else:
                if not rgb_already_in_input:
                    check(rt.cudaMemcpyAsync(
                        int(input_tensor.data.ptr), int(rgb0_ptr),
                        rgb_bytes, d2d, stream_ptr), 'rife stage rgb0')
                    check(rt.cudaMemcpyAsync(
                        int(input_tensor.data.ptr) + rgb_bytes, int(rgb1_ptr),
                        rgb_bytes, d2d, stream_ptr), 'rife stage rgb1')
                drm_used_map = load_drm(cur_idx) if drm_dir else None
                drba_ready_t = False
                if drba_on:
                    if drba_first:
                        drba_first = False
                    else:
                        if not drba_ctx.execute_async_v3(stream_handle=int(stream_ptr)):
                            raise RuntimeError('DRBA 光流引擎执行失败')
                        _gap_len = max(1, cur_idx - prev_idx)
                        _ratio10 = np.float32(prev_gap_len / _gap_len)
                        prev_gap_len = _gap_len
                        with ext_stream:
                            drba_kernel(((plane + 255) // 256,), (256,),
                                        (drba_flow_out, drba_prev_mag,
                                         input_tensor, plane, _ratio10))
                            _strength = float(getattr(args, 'drba_strength', 1.0))
                            if _strength != 1.0:
                                drba_scale(((plane + 255) // 256,), (256,),
                                           (input_tensor, plane, np.float32(_strength)))
                        drba_ready_t = True
                        drm_used += 1
                for k in range(1, h + 1):
                    alpha = timeline.timestep(k, h)
                    if drba_ready_t:
                        if h > 1:
                            with ext_stream:
                                drba_offset(((plane + 255) // 256,), (256,),
                                            (input_tensor, plane, np.float32(alpha - 0.5)))
                    elif drm_host is None:
                        with ext_stream:
                            set_timestep_kernel(
                                ((plane + 255) // 256,), (256,),
                                (input_tensor, plane, np.float32(alpha)))
                    else:
                        if drm_used_map is None:
                            drm_missing += 1
                        else:
                            drm_host[:] = drm_used_map
                            check(rt.cudaMemcpyAsync(
                                int(input_tensor.data.ptr) + 6 * plane * 4,
                                int(drm_host.ctypes.data), plane * 4,
                                rt.cudaMemcpyKind.cudaMemcpyHostToDevice,
                                stream_ptr), 'upload drm')
                            drm_used += 1
                    gpu_begin()
                    infer_rife()
                    apply_ui_protect(rgb0_ptr, out_ptr, prev_idx, cur_idx, alpha, ui_drop_map)
                    gpu_end('A_infer')
                    gpu_begin()
                    middle_to_output()
                    sync()
                    gpu_end('A_yuvout')
                    tick('4_infer')
                    bitstream.write(packets_to_bytes(encoder.Encode(middle_frame)))
                    tick('5_encode_mid')
                    encoded_middle += 1
                    rife_frames += 1

        sync()
        bitstream.write(packets_to_bytes(encoder.Encode(native_frame_obj)))
        tick('6_encode_orig')
        encoded_original += 1
        if args.progress:
            done_units = encoded_original + encoded_middle
            report_progress('render', current=done_units,
                            total=out_frames,
                            src=cur_idx + 1, src_total=src_frames)

    thumb_prev = None
    pending_trans = None
    prev_online_raw = False
    prev_was_cut = False

    try:
        with bitstream_path.open('wb') as bitstream:
            while True:
                if args.max_frames and index >= args.max_frames:
                    break
                frames = decoder.get_batch_frames(1)
                if not frames:
                    break
                frame = frames[0]
                views = frame.cuda()
                if len(views) != 2:
                    raise RuntimeError('NVDEC native frame does not have two planes')
                tick('1_decode')

                # 调度模式：先跳过非保留帧，避免在已丢弃的帧上浪费差分核调用
                if keep_set is not None and index not in keep_set:
                    if ui_protect_active and have_prev and len(cur_ui_drops) < MAX_UI_DROPPED:
                        buf = cur_ui_pool[len(cur_ui_drops)]
                        to_rgb_buf(buf, views, 0)
                        cur_ui_drops[index] = int(buf.data.ptr)
                    sync()
                    index += 1
                    continue

                is_cut = False
                static_gap = False
                box_diff = 999.0
                if scene_detect:
                    y_cai = views[0].__cuda_array_interface__
                    y_ptr = int(y_cai["data"][0])
                    y_pitch = int(y_cai["strides"][0])
                    if have_ref:
                        check(rt.cudaMemsetAsync(int(diff_stats.data.ptr), 0, 64, stream_ptr),
                              'memset diff')
                        with ext_stream:
                            diff_kernel(diff_grid, diff_block,
                                        (y_ptr, y_pitch,
                                         int(diff_ref.data.ptr), width,
                                         0, 0,
                                         width, height,
                                         int(diff_stats.data.ptr)))
                    sync()
                    if have_ref:
                        st = diff_stats.get()
                        pix = max(1, int(st[7].item()))
                        scale = 4.0 if dec_fmt == 'P010' else 1.0
                        mean_diff = float(st[0].item()) / pix / scale
                        box_diff = float(st[2].item()) / pix / scale
                        box4_diff = float(st[3].item()) / pix / scale
                        max_t4 = float(st[4].item()) / 1000.0 / scale
                        peak_tile = max(0.0, max_t4 - box4_diff)
                        is_cut = mean_diff >= scene_thr
                        if not is_cut and index in static_rows:
                            static_gap = True
                        elif (skip_static > 0 and not is_cut
                              and box_diff < skip_static and peak_tile < 5.0):
                            static_gap = True
                        if static_gap and index in force_infer:
                            static_gap = False
                        if auto and box_diff < dup_thr and peak_tile < 5.0:
                            pending += 1
                            index += 1
                            continue
                else:
                    sync()
                tick('2_diff')

                # 更新参照帧（"上一保留帧"的 Y 平面），需在跳过判断后、处理本帧前完成
                if scene_detect:
                    item = 2 if dec_fmt == 'P010' else 1
                    row_bytes = width * item
                    check(rt.cudaMemcpy2DAsync(
                        int(diff_ref.data.ptr), row_bytes, y_ptr, y_pitch * item,
                        row_bytes, height,
                        rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_ptr),
                        'update diff ref')
                    have_ref = True

                thumb_cur = extract_thumb(views) if is_hybrid else None

                if not have_prev:
                    if use_lookahead:
                        to_rgb_buf(pend_rgb1, views, 0)
                        copy_native_to_buf(views, pend_native_buf)
                        first_frame = pend_native_frame
                    else:
                        to_rgb(views, 0)
                        to_rgb(views, 3)
                        first_frame = prepare_native_frame(views)
                    sync()
                    bitstream.write(packets_to_bytes(
                        encoder.Encode(first_frame)))
                    tick('6_encode_orig')
                    encoded_original += 1
                    have_prev = True
                    last_views = views
                    thumb_prev = thumb_cur
                    prev_keep = index
                    index += 1
                    if args.progress:
                        report_progress('render', current=encoded_original + encoded_middle,
                                        total=out_frames, src=index, src_total=src_frames)
                    continue

                # 该间隙要补几帧：每帧的 timestep 是 k/(h+1)
                if keep_set is not None:
                    h = insert_before.get(index, 1)
                else:
                    h = max(0, slot(index) - slot(prev_keep) - 1)
                pending = 0

                sched_gimm = False
                online_raw = False
                if is_hybrid and h > 0 and not is_cut and not static_gap:
                    r_code = engine_route.get(index, 0) if engine_route else 0
                    if r_code == 1:
                        sched_gimm = True
                    elif r_code == 2:
                        sched_gimm = False
                    elif scene_detect and box_diff < 1.0:
                        online_raw = False
                    else:
                        online_raw = online_dis_trigger(thumb_prev, thumb_cur)
                        online_dis_calls += 1
                thumb_prev = thumb_cur

                if use_lookahead:
                    cur_meta = (h, is_cut, static_gap, index, prev_keep,
                                sched_gimm, online_raw, dict(cur_ui_drops))
                    cur_ui_drops.clear()
                    if pending_trans is not None:
                        (p_h, p_cut, p_static, p_idx, p_prev, p_sg, p_or, p_drops) = pending_trans
                        use_gimm_p = (
                            (not p_cut) and (not p_static) and (
                                p_sg
                                or p_or
                                or (prev_online_raw and not prev_was_cut)
                                or (online_raw and not is_cut)
                            )
                        )
                        emit_transition(
                            bitstream,
                            int(pend_rgb0.data.ptr),
                            int(pend_rgb1.data.ptr),
                            pend_native_frame,
                            p_h, p_cut, p_static, p_idx, p_prev,
                            use_gimm=use_gimm_p,
                            rgb_already_in_input=False,
                            ui_drop_map=p_drops,
                        )
                        prev_online_raw = p_or
                        prev_was_cut = p_cut
                    # 指针轮换：旧 pend_rgb1 (= prev_keep) 零拷贝晋升为新 pend_rgb0，新帧直接写进 pend_rgb1
                    pend_rgb0, pend_rgb1 = pend_rgb1, pend_rgb0
                    if ui_protect_active:
                        pend_ui_pool, cur_ui_pool = cur_ui_pool, pend_ui_pool
                    to_rgb_buf(pend_rgb1, views, 0)
                    copy_native_to_buf(views, pend_native_buf)
                    pending_trans = cur_meta
                else:
                    check(rt.cudaMemcpyAsync(
                        int(input_tensor.data.ptr) + 0,
                        int(input_tensor.data.ptr) + 3 * plane * 4,
                        3 * plane * 4,
                        rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                        stream_ptr), 'copy previous frame')
                    to_rgb(views, 3)
                    use_gimm_now = is_gimm_only or (is_hybrid and (sched_gimm or online_raw))
                    emit_transition(
                        bitstream,
                        int(input_tensor.data.ptr),
                        int(input_tensor.data.ptr) + 3 * plane * 4,
                        prepare_native_frame(views),
                        h, is_cut, static_gap, index, prev_keep,
                        use_gimm=use_gimm_now,
                        rgb_already_in_input=True,
                        ui_drop_map=cur_ui_drops,
                    )
                    cur_ui_drops.clear()
                    last_views = views

                prev_keep = index
                index += 1
                if index % 20 == 0:
                    print(f'processed {index}/{src_frames or "?"} frames',
                          flush=True)

            # 冲洗混合 1 帧前瞻队列里的最后一个过渡
            if use_lookahead and pending_trans is not None:
                (p_h, p_cut, p_static, p_idx, p_prev, p_sg, p_or, p_drops) = pending_trans
                use_gimm_p = (
                    (not p_cut) and (not p_static) and (
                        p_sg
                        or p_or
                        or (prev_online_raw and not prev_was_cut)
                    )
                )
                emit_transition(
                    bitstream,
                    int(pend_rgb0.data.ptr),
                    int(pend_rgb1.data.ptr),
                    pend_native_frame,
                    p_h, p_cut, p_static, p_idx, p_prev,
                    use_gimm=use_gimm_p,
                    rgb_already_in_input=False,
                    ui_drop_map=p_drops,
                )
                pending_trans = None

            # 末尾若是一段重复帧 / 还有槽位没填，没有"下一帧"可以挂插值：
            # 直接重复最后一帧补足槽位数，否则静态片尾（片尾卡、定格）会被裁掉。
            if keep_set is None and have_prev:
                tail = timeline.slot(index, ratio) - 1 - slot(prev_keep)
                if tail > 0:
                    if use_lookahead:
                        tail_frame = pend_native_frame
                    else:
                        tail_frame = prepare_native_frame(last_views)
                        sync()
                    for _ in range(tail):
                        bitstream.write(packets_to_bytes(encoder.Encode(tail_frame)))
                        encoded_original += 1
                    print(f'Tail: appended {tail} frames to keep the duration',
                          flush=True)
                pending = 0
            bitstream.write(packets_to_bytes(encoder.EndEncode()))
        elapsed = time.perf_counter() - started
        if drm_dir:
            print("[DRBA] timestep map: %d gaps used, %d fell back to constant" % (drm_used, drm_missing), flush=True)
        if prof_on and prof:
            print('--- stage profile (CPU=主线程CPU, WAIT=墙钟) ---', flush=True)
            total_cpu = sum(v[0] for v in prof.values())
            for name in sorted(prof):
                cpu, wall, hits = prof[name]
                print(f'  {name:14s} hits={hits:6d}  cpu={cpu:7.3f}s '
                      f'({cpu / max(1e-9, total_cpu) * 100:5.1f}%)  '
                      f'wall={wall:7.3f}s', flush=True)
            print(f'  {"TOTAL":14s} cpu={total_cpu:7.3f}s  wall={elapsed:7.3f}s  '
                  f'CPU份额={total_cpu / max(1e-9, elapsed) * 100:.1f}%', flush=True)
            print('--- CUDA event 计时（真正的 GPU 时间）---', flush=True)
            for name in sorted(gpu_ms):
                total_ms, hits = gpu_ms[name]
                print(f'  {name:16s} hits={hits:6d}  gpu={total_ms:8.1f} ms  '
                      f'{total_ms / max(1, hits):6.2f} ms/次', flush=True)
        if static_skipped:
            print(f'Skip-static: {static_skipped} 个静止/黑屏插值帧直接复制，'
                  f'省掉 {static_skipped} 次推理', flush=True)
        if ui_protect_active:
            print(f'UI protect: mode={ui_protect_mode}, boxes={ui_n_boxes}, '
                  f'applied={ui_applied_frames} 个插值帧', flush=True)
        if is_hybrid:
            tot_inf = max(1, rife_frames + gimm_frames)
            print(f'Hybrid router: RIFE({rife_model})={rife_frames} 帧, '
                  f'GIMM({eff_gimm_profile})={gimm_frames} 帧 '
                  f'({gimm_frames / tot_inf * 100:.1f}%), online_dis={online_dis_calls} 次',
                  flush=True)
        print(f'GPU pipeline: {index} source frames, {encoded_original} original + '
              f'{encoded_middle} interpolated encodes, {elapsed:.2f}s'
              + (f', {scene_holds} interpolated slots frozen at scene cuts'
                 if scene_detect else ''),
              flush=True)
        if not is_cpu_encoder:
            mux_native(source, bitstream_path, target, out_fps, codec, info)
        succeeded = True
    finally:
        if not succeeded:
            bitstream_path.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
    if not args.keep_bitstream:
        bitstream_path.unlink(missing_ok=True)
    if args.progress:
        emitted = encoded_original + encoded_middle
        report_progress('done', current=emitted, total=max(emitted, out_frames),
                        output=str(target))
    if gimm_pipe is not None:
        gimm_pipe.close()
    del decoder, encoder, middle_frame, input_tensor, output_tensor
    del pend_rgb0, pend_rgb1, pend_native_buf, pend_native_frame, thumb_dev
    del orig_enc_buf, orig_enc_frame
    import gc
    gc.collect()
    check(rt.cudaStreamDestroy(stream_ptr), 'stream destroy')
    print(f'Source: {info["codec"]} {info["bit_depth"]}-bit / {info["matrix"]} / '
          f'{info["range"]}  Output: {codec} {8 if enc_fmt == "NV12" else 10}-bit')
    print(f'Output: {target}')
    print(f'Elapsed: {elapsed:.3f}s  Source FPS: {fps:g}  Output FPS: {out_fps:g}')


def run(args):
    """统一走原生色深/10-bit/多编码器/混合路由零拷贝管线（已移除旧 8-bit RGBP H.264 原型分支）。"""
    return run_native(args)


def load_schedule(path):
    """Read a KeepIndex,InsertAfter[,Chroma[,Static[,Engine]]] CSV.

    Returns (keep_set, insert_before, total, force_infer, static_rows, engine_route):
    * ``insert_before`` maps a kept source frame index to the number of frames
      to synthesize between the previous kept frame and this one;
    * ``force_infer`` marks gaps with subtle real changes (chroma jump / small
      icon / text fade) that MUST NOT be skipped by ``--skip-static``;
    * ``static_rows`` marks verified true-static spans (start & end frames
      identical) that should be copied directly without inference;
    * ``engine_route`` (optional col 5) maps a kept frame index to 0=online verify,
      1=pre-flagged GIMM, 2=confirmed RIFE.
    """
    import csv
    rows = []
    force_infer: set[int] = set()
    static_rows: set[int] = set()
    engine_route: dict[int, int] = {}
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        has_engine = bool(reader.fieldnames and 'Engine' in reader.fieldnames)
        for row in reader:
            index = int(row['KeepIndex'])
            rows.append((index, int(row['InsertAfter'])))
            try:
                if int(row.get('Chroma') or 0):
                    force_infer.add(index)
            except (TypeError, ValueError):
                pass
            try:
                if int(row.get('Static') or 0):
                    static_rows.add(index)
            except (TypeError, ValueError):
                pass
            if has_engine:
                try:
                    engine_route[index] = int(row.get('Engine') or 0)
                except (TypeError, ValueError):
                    engine_route[index] = 0
    if not rows:
        raise ValueError(f'Empty schedule: {path}')
    keep = {index for index, _ in rows}
    insert_before = {}
    for i in range(len(rows) - 1):
        insert_before[rows[i + 1][0]] = rows[i][1]
    total = len(rows) + sum(count for _, count in rows[:-1])
    return keep, insert_before, total, force_infer, static_rows, engine_route


def _compute_cam_jerks(models, raw_ys, w0, h0, scale_full):
    """基于相邻帧 4-DOF 相似变换计算抗底片节拍与前景拉偏的相机二阶急转强度（CamJerk）。

    平滑运镜/缩放叠在 30/24/20fps 底片上时，底片更新帧（高 FlowRes）的前景动作会把
    RANSAC 相机向量短暂拉偏，而重复帧（低 FlowRes < 1.5 px）反映的是纯净相机速度。
    因此：
    * 对低残差间隙（``flow_res < 1.5``），优先在 ±3 帧内与同样低残差的干净间隙比较
      4 角速度差并取最小值：30→60、24→60（3:2）与 20→60 平滑缩放均落回 <0.3 px，
      而高频剧烈震屏（含相邻帧 RANSAC 失效的隔帧强甩）速度方向剧变，仍保持高值（>2.0 px）；
    * 其余间隙回退到 ±1 / ±2 有效邻域速度差，且当 ±1 缺失时不把 ±2 清零。
    """
    n = len(models)
    if n == 0:
        return []
    m_arr = np.asarray(models, dtype=np.float64)
    ry_arr = np.asarray(raw_ys, dtype=np.float64)
    a = m_arr[:, 0]
    b = m_arr[:, 1]
    tx = m_arr[:, 2]
    ty = m_arr[:, 3]
    fres = m_arr[:, 5]
    nv = m_arr[:, 6]
    ninl = m_arr[:, 7]

    valid = (nv >= 12.0) & (ninl >= 8.0) & (ry_arr < 18.0)
    clean_cam = valid & (fres >= 0.0) & (fres < 1.5)

    cx = np.array([0.0, float(w0), 0.0, float(w0)], dtype=np.float64)
    cy = np.array([0.0, 0.0, float(h0), float(h0)], dtype=np.float64)
    sf = float(scale_full)
    # 向量化计算全部帧的 4 角位移向量 (n, 4, 2)，保持与原 float64->float32 路径一致
    dx = ((a[:, None] * cx[None, :] - b[:, None] * cy[None, :] + tx[:, None]) - cx[None, :]) * sf
    dy = ((b[:, None] * cx[None, :] + a[:, None] * cy[None, :] + ty[:, None]) - cy[None, :]) * sf
    vx = np.where(valid[:, None], dx, 0.0).astype(np.float32)
    vy = np.where(valid[:, None], dy, 0.0).astype(np.float32)

    inf = np.float32(np.inf)

    def _pair_dist(d: int, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (向后看 i-d 的距离数组, 向前看 i+d 的距离数组)，无效处为 +inf。"""
        back = np.full(n, inf, dtype=np.float32)
        fwd = np.full(n, inf, dtype=np.float32)
        if d >= n:
            return back, fwd
        both = mask[:-d] & mask[d:]
        if np.any(both):
            ddx = vx[d:] - vx[:-d]
            ddy = vy[d:] - vy[:-d]
            dist = np.hypot(ddx, ddy).mean(axis=1, dtype=np.float32)
            back[d:] = np.where(both, dist, inf)
            fwd[:-d] = np.where(both, dist, inf)
        return back, fwd

    c1_b, c1_f = _pair_dist(1, clean_cam)
    c2_b, c2_f = _pair_dist(2, clean_cam)
    c_near = np.minimum(np.minimum(c1_b, c1_f), np.minimum(c2_b, c2_f))
    c3_b, c3_f = _pair_dist(3, clean_cam)
    c_far = np.minimum(c3_b, c3_f)
    c_best = np.where(np.isfinite(c_near), c_near, c_far)

    v1_b, v1_f = _pair_dist(1, valid)
    v2_b, v2_f = _pair_dist(2, valid)
    s1_min = np.minimum(v1_b, v1_f)
    s2_min = np.float32(0.75) * np.minimum(v2_b, v2_f)
    v_best = np.minimum(s1_min, s2_min)

    use_clean = clean_cam & np.isfinite(c_best)
    out = np.where(use_clean, c_best, v_best)
    out = np.where(valid & np.isfinite(out), out, 0.0)
    return [float(x) for x in out]


def analyze_file(args):
    """只做差分与稀疏光流，不推理不编码：单趟 NVDEC 解码 + B0 + B2_gpu 双通道统计。

    输出 CSV 十一列：
      ``Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak,FlowRes,CamMag,CamJerk,FlowValid``
    其中 B0 通道（像素/分块）：
      Y          = 全分辨率平均 |ΔY|（8-bit 尺度）
      Chroma     = mean|ΔU| + mean|ΔV|
      BoxY       = 8x8 去噪块平均差（压制 H.264/HEVC 高频压制噪声）
      PeakTile   = 32x32 局部最强 4x4 去噪块超额差（捕获小图标/局部文字变化）
      SignedY    = 全图带符号均值 mean(ΔY)（捕获纯黑背景单向文字渐变）
      AnchorPeak = 相对动态锚点帧的 32x32 局部超额漂移（区分呼吸微变与真静止）
    B2_gpu 通道（相机运动补偿，全部归一化到 1080p 等效像素）：
      FlowRes    = 扣除全局 4-DOF 相机运动后的截尾上分位残差（追踪失效时为 -1）
      CamMag     = 4 角平均全局相机位移（区分静镜头与平移/缩放/微摇）
      CamJerk    = 抗一拍二污染的相机二阶急转强度（区分平滑运镜与剧烈高频震屏）
      FlowValid  = 通过纹理与反向一致性校验的有效追踪点数（0..576，<12 视为失效）
    """
    ensure_kernels()
    source = args.input.resolve()
    if not source.is_file():
        raise ValueError(f'Input does not exist: {source}')

    probe = nvc.SimpleDecoder(str(source), gpu_id=0, use_device_memory=True,
                              output_color_type=nvc.OutputColorType.NATIVE)
    meta = probe.get_stream_metadata()
    del probe
    width, height = int(meta.width), int(meta.height)
    fps = float(meta.average_fps) or 30.0
    info = probe_source(source)
    _codec, fmt = encoder_plan(info)
    is_p010 = (fmt == 'P010')
    item = 2 if is_p010 else 1

    cp.cuda.Device(0).use()
    stream_ptr = check(rt.cudaStreamCreate(), 'cudaStreamCreate')
    ext_stream = cp.cuda.ExternalStream(int(stream_ptr))
    module = cp.RawModule(path=str(KERNELS))
    tile_kernel = module.get_function(
        'y_tile_stats_u16' if is_p010 else 'y_tile_stats_u8')
    uv_kernel = module.get_function('uv_absdiff_u16' if is_p010 else 'uv_absdiff_u8')
    y2l0_kernel = module.get_function('p010_y_to_l0_f32' if is_p010 else 'nv12_y_to_l0_f32')
    down2_kernel = module.get_function('pyr_down_2x_f32')
    pyrlk_kernel = module.get_function('pyrlk_track_fb')
    ransac_kernel = module.get_function('ransac_similarity_and_b2')

    step = max(1, int((width * height / 100000.0) ** 0.5))
    chroma_w, chroma_h = width // 2, height // 2
    uv_samples = max(1, (chroma_w // step) * (chroma_h // step))
    uv_row_elems = chroma_w * 2
    grid_tile = ((width + 31) // 32, (height + 31) // 32)
    block_tile = (8, 8)
    scale = 4.0 if is_p010 else 1.0          # 10-bit → 8-bit 尺度

    # 是否在同一趟 NVDEC 流中并跑 Benchmark 2 伪 60fps 鉴伪四通道（S1..S4）
    out_forensics = (Path(args.dump_forensics)
                     if getattr(args, 'dump_forensics', None) else None)
    run_forensics = out_forensics is not None

    # B2_gpu（3 级）与可选 S1..S4 共享 5 级金字塔：
    # 1080p(y_ana) -> 960x540(L0) -> 480x270(L1/S4_L0) -> 240x135(L2/S4_L1) -> 120x67(S4_L2)
    if run_forensics:
        if width > 1920 or height > 1080:
            sc_ana = min(1920.0 / float(width), 1080.0 / float(height))
            w_ana = max(64, int(round(width * sc_ana)) & ~7)
            h_ana = max(64, int(round(height * sc_ana)) & ~7)
        else:
            w_ana, h_ana = width, height
        w0 = max(64, (w_ana // 2) & ~1)
        h0 = max(36, (h_ana // 2) & ~1)
        w1, h1 = max(32, w0 // 2), max(18, h0 // 2)
        w2, h2 = max(16, w1 // 2), max(10, h1 // 2)
        w3, h3 = max(16, w2 // 2), max(10, h2 // 2)
    else:
        w_ana = h_ana = w3 = h3 = 0
        w0 = min(960, max(160, (width // 4) * 4))
        h0 = min(540, max(92, (height // 4) * 4))
        w1, h1 = w0 // 2, h0 // 2
        w2, h2 = w1 // 2, h1 // 2

    b2_cols, b2_rows = 32, 18
    b2_n_pts = b2_cols * b2_rows
    b2_scale = np.float32(1920.0 / float(w0))
    b2_min_grad = np.float32(6.0)
    b2_max_fb = np.float32(1.0)
    b2_inlier_thr = np.float32(0.8)
    g_l0 = ((w0 + 15) // 16, (h0 + 15) // 16)
    g_l1 = ((w1 + 15) // 16, (h1 + 15) // 16)
    g_l2 = ((w2 + 15) // 16, (h2 + 15) // 16)

    print(f'Analyze: {width}x{height} {fps:g}fps {fmt} tiles={grid_tile[0]}x{grid_tile[1]} '
          f'uv_step={step} uv_samples={uv_samples} '
          f'b2={w0}x{h0}({b2_cols}x{b2_rows})'
          + (f' forensics={w_ana}x{h_ana}(S1-S4)' if run_forensics else ''),
          flush=True)

    y_ref = cp.empty(width * height * item, dtype=cp.uint8)
    y_anchor = cp.empty(width * height * item, dtype=cp.uint8)
    uv_ref = cp.empty(max(1, uv_row_elems * chroma_h * item), dtype=cp.uint8)
    have_ref = False
    stats_buf = cp.zeros(8, dtype=cp.uint64)
    uv_acc = cp.zeros(1, dtype=cp.uint64)

    pyr_a = (cp.empty(w0 * h0, dtype=cp.float32),
             cp.empty(w1 * h1, dtype=cp.float32),
             cp.empty(w2 * h2, dtype=cp.float32))
    pyr_b = (cp.empty(w0 * h0, dtype=cp.float32),
             cp.empty(w1 * h1, dtype=cp.float32),
             cp.empty(w2 * h2, dtype=cp.float32))
    cur_p, prev_p = pyr_a, pyr_b
    pts_dev = cp.empty(b2_n_pts * 5, dtype=cp.float32)
    model_dev = cp.empty(9, dtype=cp.float32)

    # Benchmark 2 鉴伪 GPU 缓冲（仅 56 字节单行归约槽，不限视频总帧数）
    lap_th_kernel = reduce_s123_kernel = pyrlk_ext_kernel = s4_p90_kernel = None
    f_y_ring = f_lap_ring = f_th_ring = None
    cur_l3 = prev_l3 = cur_s4_pts = prev_s4_pts = f_row_dev = None
    n_pix_ana = red_blocks = 0
    g_ana = g_l3 = (1, 1)
    s4_cols, s4_rows = 64, 36
    s4_n_pts = s4_cols * s4_rows
    s4_min_grad = np.float32(1.5)
    s4_max_fb = np.float32(20.0)
    s4_min_spd = np.float32(0.5)
    if run_forensics:
        lap_th_kernel = module.get_function('fused_lap_tophat_f32')
        reduce_s123_kernel = module.get_function('reduce_s1_s2_s3_f32')
        pyrlk_ext_kernel = module.get_function('pyrlk_track_fb_ext')
        s4_p90_kernel = module.get_function('compute_s4_sparse_accel_p90')
        n_pix_ana = w_ana * h_ana
        f_y_ring = [cp.empty(n_pix_ana, dtype=cp.float32) for _ in range(3)]
        f_lap_ring = [cp.empty(n_pix_ana, dtype=cp.float32) for _ in range(3)]
        f_th_ring = [cp.empty(n_pix_ana, dtype=cp.float32) for _ in range(3)]
        cur_l3 = cp.empty(w3 * h3, dtype=cp.float32)
        prev_l3 = cp.empty(w3 * h3, dtype=cp.float32)
        cur_s4_pts = cp.empty(s4_n_pts * 6, dtype=cp.float32)
        prev_s4_pts = cp.empty(s4_n_pts * 6, dtype=cp.float32)
        f_row_dev = cp.empty(14, dtype=cp.float32)
        g_ana = ((w_ana + 15) // 16, (h_ana + 15) // 16)
        g_l3 = ((w3 + 15) // 16, (h3 + 15) // 16)
        red_blocks = min(512, (n_pix_ana + 255) // 256)

    decoder = nvc.ThreadedDecoder(
        str(source), buffer_size=8, gpu_id=0, cuda_context=0,
        cuda_stream=int(stream_ptr), use_device_memory=True,
        output_color_type=nvc.OutputColorType.NATIVE, start_frame=0,
        need_scanned_stream_metadata=False)

    rows_out: list[tuple[float, float, float, float, float, float]] = []
    models_out: list[np.ndarray] = []
    forensics_rows: list[np.ndarray] = []
    index = 0
    prev_was_active = False
    started = time.perf_counter()
    try:
        while True:
            if args.max_frames and index >= args.max_frames:
                break
            frames = decoder.get_batch_frames(1)
            if not frames:
                break
            views = frames[0].cuda()
            if len(views) != 2:
                raise RuntimeError('NVDEC native frame does not have two planes')
            y_cai = views[0].__cuda_array_interface__
            uv_cai = views[1].__cuda_array_interface__
            # PyNvVideoCodec 对 NV12 与 P016 的 strides[0] 均以元素为单位
            y_ptr, y_pitch = int(y_cai['data'][0]), int(y_cai['strides'][0])
            uv_ptr, uv_pitch = int(uv_cai['data'][0]), int(uv_cai['strides'][0])

            reset_anchor = not have_ref
            slot_cur = index % 3
            with ext_stream:
                if run_forensics:
                    y2l0_kernel(g_ana, (16, 16),
                                (y_ptr, y_pitch, width, height,
                                 f_y_ring[slot_cur], w_ana, h_ana))
                    lap_th_kernel(g_ana, (16, 16),
                                  (f_y_ring[slot_cur], f_lap_ring[slot_cur],
                                   f_th_ring[slot_cur], w_ana, h_ana))
                    down2_kernel(g_l0, (16, 16),
                                 (f_y_ring[slot_cur], w_ana, h_ana, cur_p[0], w0, h0))
                    down2_kernel(g_l1, (16, 16), (cur_p[0], w0, h0, cur_p[1], w1, h1))
                    down2_kernel(g_l2, (16, 16), (cur_p[1], w1, h1, cur_p[2], w2, h2))
                    down2_kernel(g_l3, (16, 16), (cur_p[2], w2, h2, cur_l3, w3, h3))
                else:
                    y2l0_kernel(g_l0, (16, 16),
                                (y_ptr, y_pitch, width, height, cur_p[0], w0, h0))
                    down2_kernel(g_l1, (16, 16), (cur_p[0], w0, h0, cur_p[1], w1, h1))
                    down2_kernel(g_l2, (16, 16), (cur_p[1], w1, h1, cur_p[2], w2, h2))

            if have_ref:
                check(rt.cudaMemsetAsync(int(stats_buf.data.ptr), 0, 64, stream_ptr),
                      'memset stats')
                check(rt.cudaMemsetAsync(int(uv_acc.data.ptr), 0, 8, stream_ptr),
                      'memset uv acc')
                if run_forensics and index >= 2:
                    check(rt.cudaMemsetAsync(int(f_row_dev.data.ptr), 0, 56, stream_ptr),
                          'memset forensics row')
                with ext_stream:
                    tile_kernel(grid_tile, block_tile,
                                (y_ptr, y_pitch,
                                 int(y_ref.data.ptr), width,
                                 int(y_anchor.data.ptr), width,
                                 width, height, int(stats_buf.data.ptr)))
                    uv_kernel(((uv_samples + 255) // 256,), (256,),
                              (uv_ptr, uv_pitch,
                               int(uv_ref.data.ptr), uv_row_elems,
                               chroma_w, chroma_h, step,
                               int(uv_acc.data.ptr)))
                    pyrlk_kernel((b2_n_pts,), (256,),
                                 (prev_p[0], cur_p[0], w0, h0,
                                  prev_p[1], cur_p[1], w1, h1,
                                  prev_p[2], cur_p[2], w2, h2,
                                  b2_cols, b2_rows, b2_min_grad, b2_max_fb,
                                  pts_dev))
                    ransac_kernel((1,), (256,),
                                  (pts_dev, b2_n_pts, w0, h0,
                                   b2_scale, b2_inlier_thr, model_dev))
                    if run_forensics:
                        pyrlk_ext_kernel(
                            (s4_n_pts,), (256,),
                            (prev_p[1], cur_p[1], w1, h1,
                             prev_p[2], cur_p[2], w2, h2,
                             prev_l3, cur_l3, w3, h3,
                             s4_cols, s4_rows, s4_min_grad, s4_max_fb,
                             cur_s4_pts))
                        if index >= 2:
                            sp = (index - 2) % 3
                            sc = (index - 1) % 3
                            sn = slot_cur
                            reduce_s123_kernel(
                                (red_blocks,), (256,),
                                (f_y_ring[sp], f_y_ring[sc], f_y_ring[sn],
                                 f_lap_ring[sp], f_lap_ring[sc], f_lap_ring[sn],
                                 f_th_ring[sp], f_th_ring[sc], f_th_ring[sn],
                                 n_pix_ana, f_row_dev))
                            s4_p90_kernel(
                                (1,), (256,),
                                (prev_s4_pts, cur_s4_pts,
                                 s4_cols, s4_rows, w1, h1,
                                 s4_min_spd, int(f_row_dev.data.ptr) + 13 * 4))
                check(rt.cudaStreamSynchronize(stream_ptr), 'analyze sync')
                st = stats_buf.get()
                pix = max(1, int(st[7].item()))
                raw_y = float(st[0].item()) / pix / scale
                sig_i64 = int(np.uint64(st[1]).view(np.int64))
                signed_y = float(sig_i64) / pix / scale
                box_y = float(st[2].item()) / pix / scale
                box4_y = float(st[3].item()) / pix / scale
                max_t4 = float(st[4].item()) / 1000.0 / scale
                max_ta = float(st[5].item()) / 1000.0 / scale
                box4_a = float(st[6].item()) / pix / scale
                peak_tile = max(0.0, max_t4 - box4_y)
                anchor_peak = max(0.0, max_ta - box4_a)
                chroma_v = float(uv_acc.get()[0].item()) / uv_samples / scale
                rows_out.append((raw_y, chroma_v, box_y, peak_tile, signed_y, anchor_peak))
                models_out.append(model_dev.get().copy())
                if run_forensics and index >= 2:
                    forensics_rows.append(f_row_dev.get().copy())
                # 当画面出现明显运动、显著局部变化、相对锚点漂移达上限，
                # 或刚从活跃段进入安静段时刷新锚点，避免静止段背着上一帧渐变的残余差
                cur_active = (raw_y >= 0.25 or peak_tile >= 2.0)
                if (raw_y >= 1.5 or peak_tile >= 6.0 or anchor_peak >= 12.0
                        or (prev_was_active and not cur_active)):
                    reset_anchor = True
                prev_was_active = cur_active

            # 当前帧存成下一轮的参照（紧凑存储，pitch = width / uv_row_elems）
            check(rt.cudaMemcpy2DAsync(
                int(y_ref.data.ptr), width * item, y_ptr, y_pitch * item,
                width * item, height,
                rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_ptr),
                'update y ref')
            if reset_anchor:
                check(rt.cudaMemcpy2DAsync(
                    int(y_anchor.data.ptr), width * item, y_ptr, y_pitch * item,
                    width * item, height,
                    rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_ptr),
                    'update y anchor')
            check(rt.cudaMemcpy2DAsync(
                int(uv_ref.data.ptr), uv_row_elems * item, uv_ptr, uv_pitch * item,
                uv_row_elems * item, chroma_h,
                rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_ptr),
                'update uv ref')
            prev_p, cur_p = cur_p, prev_p
            if run_forensics:
                prev_l3, cur_l3 = cur_l3, prev_l3
                if have_ref:
                    prev_s4_pts, cur_s4_pts = cur_s4_pts, prev_s4_pts
            have_ref = True
            index += 1
            if args.progress and index % 120 == 0:
                done = index / fps
                event = {'index': index, 'seconds': round(done, 2)}
                print('ANALYZE_PROGRESS ' + json.dumps(event), flush=True)
    finally:
        del decoder

    cam_jerks = _compute_cam_jerks(
        models_out, [r[0] for r in rows_out], w0, h0, float(b2_scale))
    elapsed = time.perf_counter() - started
    out = Path(args.dump_diffs) if args.dump_diffs else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('w', encoding='utf-8', newline='') as handle:
            handle.write(
                'Index,Y,Chroma,BoxY,PeakTile,SignedY,AnchorPeak,'
                'FlowRes,CamMag,CamJerk,FlowValid,FlowP98\n')
            for i, ((ry, cv, by, pt, sy, ap), m, cj) in enumerate(
                    zip(rows_out, models_out, cam_jerks)):
                flow_res = float(m[5])
                cam_mag = float(m[4])
                flow_valid = int(round(float(m[6])))
                flow_p98 = float(m[8])
                handle.write(
                    f'{i + 1},{ry:.6f},{cv:.6f},{by:.6f},{pt:.6f},{sy:.6f},{ap:.6f},'
                    f'{flow_res:.5f},{cam_mag:.5f},{cj:.5f},{flow_valid},{flow_p98:.5f}\n')

    if out_forensics is not None and index > 0:
        n_pix_f = float(max(1, n_pix_ana))
        s1_arr = [0.0] * index
        s2_arr = [0.0] * index
        s3_raw = [0.0] * index
        s3_arr = [0.0] * index
        s4_acc = [0.0] * index
        s4_arr = [0.0] * index
        mot_arr = [0.0] * index
        for k, row in enumerate(forensics_rows):
            t = k + 1
            if t >= index - 1:
                break
            mot_n = float(row[0])
            mot_arr[t] = mot_n / n_pix_f
            if mot_n >= 256.0:
                lp = float(row[1]) / mot_n
                lc = float(row[2]) / mot_n
                ln = float(row[3]) / mot_n
                l_ref = 0.5 * (lp + ln)
                s1_arr[t] = (l_ref - lc) / max(l_ref, 1.0)

                p_cnt = float(row[4])
                if p_cnt >= 64.0:
                    ep = float(row[5]) / p_cnt
                    ec = float(row[6]) / p_cnt
                    en = float(row[7]) / p_cnt
                    e_ref = 0.5 * (ep + en)
                    s2_arr[t] = (min(ep, en) - ec) / max(e_ref, 1.0)
                else:
                    ep = float(row[8]) / mot_n
                    ec = float(row[9]) / mot_n
                    en = float(row[10]) / mot_n
                    e_ref = 0.5 * (ep + en)
                    s2_arr[t] = (e_ref - ec) / max(e_ref, 1.0)

                big_n = float(row[11])
                if big_n >= 128.0:
                    s3_raw[t] = float(row[12]) / big_n
            s4_acc[t] = float(row[13])
        for t in range(2, index - 2):
            s3_arr[t] = s3_raw[t] - 0.5 * (s3_raw[t - 1] + s3_raw[t + 1])
            s4_arr[t] = 0.5 * (s4_acc[t - 1] + s4_acc[t + 1]) - s4_acc[t]

        out_forensics.parent.mkdir(parents=True, exist_ok=True)
        with out_forensics.open('w', encoding='utf-8', newline='') as handle:
            handle.write('Frame,S1,S2,S3,S4,MotFrac\n')
            for t in range(index):
                handle.write(
                    f'{t},{s1_arr[t]:.6f},{s2_arr[t]:.6f},{s3_arr[t]:.6f},'
                    f'{s4_arr[t]:.6f},{mot_arr[t]:.6f}\n')

    gaps = len(rows_out)
    print(f'Analyze done: {gaps} gaps from {index} frames in {elapsed:.2f}s '
          f'({index / max(elapsed, 1e-6):.0f} fps)', flush=True)
    if out is not None:
        print(f'Analyze csv: {out}', flush=True)
    if out_forensics is not None:
        print(f'Forensics csv: {out_forensics}', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=False,
                        help='输出 mp4；--analyze-only 时不需要')
    parser.add_argument('--model', choices=ALL_MODELS, default='4.22_lite')
    parser.add_argument('--hybrid-rife', choices=tuple(MODEL_FILES), default='4.22_lite',
                        help='混合路由模式下的主力 RIFE 模型（默认 4.22_lite）')
    parser.add_argument('--hybrid-gimm', choices=('fast', 'quality'), default='fast',
                        help='混合路由模式下的大位移兜底 GIMM 档位（默认 fast 480x272）')
    parser.add_argument('--hybrid-flow-thr', type=float, default=0.036,
                        help='混合路由大位移触发阈值（光流 p98 占短边比例，默认 0.036）')
    parser.add_argument('--hybrid-pad', type=int, default=1,
                        help='混合路由同镜头时序迟滞半径（默认 ±1 帧）')
    parser.add_argument('--engine', type=Path,
                        help='Existing TensorRT engine with 1x11xHp x W input')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--keep-bitstream', action='store_true')
    parser.add_argument('--progress', action='store_true',
                        help='Emit machine-readable progress lines')
    parser.add_argument('--profile-stages', action='store_true',
                        help='Print per-stage CPU/wall breakdown at the end')
    parser.add_argument('--analyze-only', action='store_true',
                        help='只算帧间差（Y 与 UV），不推理不编码')
    parser.add_argument('--dump-diffs', type=Path, default=None,
                        help='--analyze-only 时把逐间隙特征写到这个 CSV')
    parser.add_argument('--dump-forensics', type=Path, default=None,
                        help='--analyze-only 时同趟运行 GPU 伪 60fps 鉴伪（S1..S4）并写出逐帧 CSV')
    parser.add_argument('--encoder',
                        choices=('hevc_nvenc', 'av1_nvenc', 'libx265',
                                 'libsvtav1', 'libx264'),
                        default='hevc_nvenc',
                        help='导出编码器（默认 hevc_nvenc 10-bit；支持 av1_nvenc 10-bit / libx265 / libsvtav1 / libx264）')
    parser.add_argument('--cq', type=int, default=29,
                        help='质量控制参数 CQ/CRF（NVENC/x264/x265: 0-51，AV1: 0-63，默认 29）')
    parser.add_argument('--match-source', action='store_true',
                        help='Keep the source codec, bit depth, matrix and range')
    parser.add_argument('--auto-schedule', action='store_true',
                        help='Detect duplicates on the fly and interpolate only where '
                             'content actually changes')
    parser.add_argument('--dup-threshold', type=float, default=0.5,
                        help='Mean luma diff below this counts as a duplicate (default 0.5)')
    parser.add_argument('--scene-threshold', type=float, default=20.0,
                        help='Mean luma diff at or above this is a scene cut: hold the '
                             'previous frame instead of interpolating (default 20)')
    parser.add_argument('--scene-detect', action='store_true',
                        help='Detect scene cuts even without --auto-schedule '
                             '(classic fixed-rate mode: keep every frame, but hold '
                             'interpolation at hard cuts)')
    parser.add_argument('--drm-dir', type=Path, default=None,
                        help='[DRBA] 逐像素 timestep 图目录：每帧一个 drm_%%06d.npy，'
                             'uint8、尺寸必须等于补齐后的 WxH。不给就沿用常数 timestep。')
    parser.add_argument('--drba', action='store_true',
                        help='[DRBA] 零拷贝内联模式：直接用显存里的两帧跑光流引擎，'
                             '把逐像素 timestep 写进第 6 通道。不落盘、不回主存。')
    parser.add_argument('--drba-engine', type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / 'cache' / 'zero_copy' / 'drba_flow.engine',
                        help='[DRBA] 光流引擎路径')
    parser.add_argument('--drba-kernel', type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / 'DRBA' / 'drba_kernel.cubin',
                        help='[DRBA] 逐像素 timestep 核（cubin）路径')
    parser.add_argument('--drba-strength', type=float, default=1.0,
                        help='[DRBA] 强度 0~1.5：0=关闭（等于常数 timestep），'
                             '1=官方原值，>1 冻结更硬')
    parser.add_argument('--engine-mode', choices=('static', 'dynamic'),
                        default='static',
                        help='static=每个分辨率一份引擎（最快）；'
                             'dynamic=一个引擎覆盖所有分辨率（省构建，'
                             '偏离 opt 分辨率慢 6~12%%）')
    parser.add_argument('--skip-static', type=float, default=0.0,
                        help='帧间差低于此值（8-bit 灰阶）的间隙不跑插值，'
                             '直接复制当前帧。帧数/节奏不变，只省算力。0=关闭。')
    parser.add_argument('--target-fps', type=float, default=None,
                        help='Target output frame rate: every source frame is mapped onto '
                             'the output slot grid, so any ratio works (1.5x, 2.4x, ...). '
                             'Must be >= source fps.')
    parser.add_argument('--schedule', type=Path,
                        help='CSV with KeepIndex,InsertAfter: only keep listed '
                             'source frames and insert that many frames after '
                             'each one. Overrides the fixed 2x multiplier.')
    parser.add_argument('--ui-protect', choices=('off', 'boxes', 'auto'),
                        default='off',
                        help='去重补帧时把丢弃源帧中 60fps 跳动 UI 像素无损贴回合成帧：'
                             'boxes=仅手选框内自动差分；auto=全图自动差分')
    parser.add_argument('--ui-boxes', type=str, default='',
                        help='归一化 UI 保护框列表（x0,y0,x1,y1;...）')
    parser.add_argument('--ui-diff-thr', type=float, default=8.0,
                        help='重复间隙 UI 差分贴回阈值（8-bit RGB 最大通道差，默认 8.0）')
    args = parser.parse_args()
    if args.analyze_only:
        sys.exit(analyze_file(args))
    if args.output is None:
        parser.error('--output 是必需的（除非用 --analyze-only）')
    if not 0 <= args.cq <= 63:
        parser.error('--cq must be between 0 and 63')
    run(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise
