from __future__ import annotations

"""VRAM capacity hints for ASR models.

ASR workers are now required to load on CUDA VRAM unless CPU is explicitly
chosen.  Physical VRAM cannot be enlarged, so this module estimates whether the
current model choice can fit and warns before a run.
"""

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

from . import asr_models, config

_cal_lock = threading.Lock()


def _cal_file() -> Path:
    return config.DATA_DIR / 'vram_calibration.json'


def _load_cal() -> dict:
    try:
        p = _cal_file()
        d = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


_gpu_name_cache = None


def _gpu_key() -> str:
    """Identify the current GPU so measured calibration is never shared across
    different cards.  Cached per process (nvidia-smi is only run once)."""
    global _gpu_name_cache
    if _gpu_name_cache is None:
        try:
            g = gpu_info()
            _gpu_name_cache = str((g or {}).get('name') or 'nogpu')
        except Exception:
            _gpu_name_cache = 'nogpu'
    return _gpu_name_cache


def record_calibration(engine: str, backend: str, compute_type: str, peak_mb: int) -> None:
    """Store an observed peak (MiB) so future estimates self-calibrate per machine."""
    if not peak_mb or peak_mb <= 0:
        return
    gk = _gpu_key()
    key = f'{gk}|{engine}|{backend}|{compute_type or ""}'
    with _cal_lock:
        d = _load_cal()
        prev = d.get(key) or {}
        d[key] = {'peak_mb': max(int(peak_mb), int(prev.get('peak_mb') or 0)),
                  'samples': int(prev.get('samples') or 0) + 1,
                  'engine': engine, 'backend': backend, 'compute_type': compute_type or '', 'gpu': gk}
        try:
            config.ensure_dirs()
            tmp = _cal_file().with_suffix('.json.tmp')
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, _cal_file())
        except Exception:
            pass


def get_calibration(engine: str, backend: str, compute_type: str = '', any_fallback: bool = True):
    gk = _gpu_key()
    with _cal_lock:
        d = _load_cal()
    e = d.get(f'{gk}|{engine}|{backend}|{compute_type}')
    if e:
        return int(e['peak_mb'])
    if not any_fallback:
        return None
    best = None
    for v in d.values():
        if (v.get('engine') == engine and v.get('backend') == backend
                and v.get('gpu', gk) == gk):
            best = max(best or 0, int(v['peak_mb']))
    return best


def has_calibration(engine: str, backend: str, settings: dict[str, Any]) -> bool:
    if backend == 'faster_whisper':
        ck = str(settings.get('faster_whisper_compute_type') or 'auto')
        return get_calibration(engine, backend, '' if ck == 'auto' else ck, ck == 'auto') is not None
    return get_calibration(engine, backend, '', True) is not None


def _num(x: str) -> int:
    try:
        return int(float(x.strip()))
    except Exception:
        return 0


def gpu_info() -> dict[str, Any] | None:
    """Query the first NVIDIA GPU with nvidia-smi; None if unavailable."""
    try:
        cp = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,memory.free',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=6, encoding='utf-8', errors='replace')
        if cp.returncode != 0:
            return None
        line = next((x for x in cp.stdout.splitlines() if x.strip()), '')
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5:
            return None
        return {
            'index': _num(parts[0]), 'name': parts[1],
            'total_mb': _num(parts[2]), 'used_mb': _num(parts[3]), 'free_mb': _num(parts[4]),
        }
    except Exception:
        return None


def _file_mb(p: str | Path) -> float:
    try:
        return Path(p).stat().st_size / (1024.0 * 1024.0)
    except OSError:
        return 0.0


def _qwen_weights_mb(path: str | Path) -> float:
    total = 0.0
    try:
        for p in Path(path).rglob('*'):
            try:
                if p.is_file() and p.suffix.lower() in ('.safetensors', '.bin', '.pt'):
                    total += p.stat().st_size / (1024.0 * 1024.0)
            except OSError:
                continue
    except OSError:
        pass
    return total


def estimate_model_vram(engine: str, settings: dict[str, Any]) -> int | None:
    """Rough VRAM estimate in MiB for one engine (None when model path is unknown)."""
    m = asr_models.get_model(engine, settings)
    if not m:
        return None
    backend = str(m.get('backend') or '')
    # Prefer a measured peak from a previous run on THIS machine (self-calibrating).
    if backend == 'faster_whisper':
        ck = str(settings.get('faster_whisper_compute_type') or 'auto')
        cal = get_calibration(engine, backend, '' if ck == 'auto' else ck, ck == 'auto')
    else:
        cal = get_calibration(engine, backend, '', True)
    if cal:
        return int(round(cal * 1.05))
    if backend == 'whisper':
        path = str(m.get('path') or '')
        w = _file_mb(path)
        if w <= 0:
            return None
        # openai-whisper (PyTorch) needs much more than its .pt weights: CUDA context,
        # fp16 conversion + decoder/beam/word-timestamp buffers.  Measured peak
        # deltas on this app's RTX 5080 (short20.wav, default settings, nvidia-smi
        # 0.15s polling): large-v2/v3 ~11.7 GB, large-v3-turbo ~5.6 GB.  The old
        # weight*1.05+900 formula (3.9 / 2.5 GB) underestimated by 2-3x.
        name = Path(path).name.lower()
        if 'turbo' in name:
            return int(round(w * 2.8 + 1300))
        if 'tiny' in name:
            return max(1024, int(round(w * 1.5 + 900)))
        if 'base' in name:
            return max(1200, int(round(w * 1.5 + 1000)))
        if 'small' in name:
            return max(2200, int(round(w * 1.8 + 1300)))
        if 'medium' in name:
            return max(4500, int(round(w * 2.2 + 2000)))
        return int(round(w * 2.7 + 3700))
    if backend == 'faster_whisper':
        p = Path(m.get('path') or '')
        w = _file_mb(p / 'model.bin') if p.name else 0.0
        if w <= 0:
            w = _qwen_weights_mb(p)
        if w <= 0:
            return None
        # CTranslate2 weights on disk are fp16; scale by the chosen compute type.
        # Measured peak delta for CT2 ChickenRice (2.94 GB, bfloat16): ~4.2 GB.
        ct = str(settings.get('faster_whisper_compute_type') or 'auto').lower()
        factor = {'int8': 0.55, 'int8_float16': 0.6, 'int8_bfloat16': 0.6, 'float32': 2.0}.get(ct, 1.0)
        return int(round(w * factor * 1.05 + 1250))
    if backend == 'qwen3':
        w = _qwen_weights_mb(m.get('path') or '')
        a = _qwen_weights_mb(settings.get('qwen_aligner_dir') or '') if settings.get('qwen_aligner_dir') else 0.0
        if w <= 0:
            return None
        try:
            bs = max(1, min(8, int(settings.get('qwen_batch_size') or 4)))
        except Exception:
            bs = 4
        # Measured peak delta on RTX 5080 (short20.wav): ~6.3-7.1 GB for the
        # 1.7B ASR + 0.6B ForcedAligner; keep a small safety margin.
        return int(round((w + a) * 1.02 + 700 + bs * 60))
    return None


def _fnum(v: Any, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def tier_rules(settings: dict[str, Any] | None = None) -> dict[str, float]:
    """User-configurable tier cutoffs and warning margins (all sized in MiB / %)."""
    s = settings or {}
    light = max(1.0, _fnum(s.get('asr_tier_light_mb'), 4500))
    medium = max(light, _fnum(s.get('asr_tier_medium_mb'), 8000))
    warn = max(1.0, min(100.0, _fnum(s.get('asr_vram_warn_percent'), 90)))
    reserve = max(0.0, _fnum(s.get('asr_vram_reserve_mb'), 512))
    return {'light_mb': light, 'medium_mb': medium, 'warn_percent': warn, 'reserve_mb': reserve}


def tier_for(mb: int | float | None, settings: dict[str, Any] | None = None) -> str:
    if mb is None:
        return '未知'
    r = tier_rules(settings)
    if float(mb) <= r['light_mb']:
        return '轻档'
    if float(mb) <= r['medium_mb']:
        return '中档'
    return '重档'


def effective_vram_mb(engine: str, settings: dict[str, Any]) -> int | None:
    """A user VRAM override wins; otherwise use the file-size based estimate."""
    overrides = settings.get('asr_model_vram_overrides') or {}
    if isinstance(overrides, dict):
        try:
            v = float(overrides.get(engine))
            if v > 0:
                return int(round(v))
        except Exception:
            pass
    return estimate_model_vram(engine, settings)


def tier_label_for(engine: str, mb: int | float | None, settings: dict[str, Any]) -> str:
    labels = settings.get('asr_model_tier_labels') or {}
    if isinstance(labels, dict):
        custom = str(labels.get(engine) or '').strip()
        if custom:
            return custom
    return tier_for(mb, settings)


def preflight(settings: dict[str, Any], engines: list[str] | None = None) -> dict[str, Any]:
    """Return GPU snapshot, per-model estimates and human-readable warnings."""
    if engines is None:
        ids = asr_models.engine_ids(settings)
        engines = [e for e in (settings.get('asr_engines') or []) if e in ids]
    gpu = gpu_info()
    rules = tier_rules(settings)
    models: list[dict[str, Any]] = []
    seen = set()
    for e in engines:
        if e in seen:
            continue
        seen.add(e)
        m = asr_models.get_model(e, settings) or {}
        auto_est = estimate_model_vram(e, settings)
        est = effective_vram_mb(e, settings)
        models.append({'engine': e, 'label': m.get('label') or e,
                       'backend': m.get('backend') or '', 'estimate_mb': est,
                       'auto_estimate_mb': auto_est,
                       'tier': tier_label_for(e, est, settings),
                       'custom_vram': bool(isinstance(settings.get('asr_model_vram_overrides'), dict)
                                           and e in (settings.get('asr_model_vram_overrides') or {})),
                       'custom_tier': bool(isinstance(settings.get('asr_model_tier_labels'), dict)
                                           and str((settings.get('asr_model_tier_labels') or {}).get(e) or '').strip())})
    warnings: list[str] = []
    notes: list[str] = []
    estimates = [m['estimate_mb'] for m in models if m.get('estimate_mb') is not None]
    peak = max(estimates) if estimates else None
    if gpu is None:
        warnings.append('未检测到 NVIDIA 显卡 / nvidia-smi。ASR 已禁止静默退回系统内存（CPU）：'
                        'GPU 加载会直接报错并提示；如确实想用 CPU，请到设置 → ① ASR 的“本地 ASR 运行设备”里明确选择 CPU。')
    else:
        total = int(gpu.get('total_mb') or 0)
        free = int(gpu.get('free_mb') or 0)
        if peak is not None and total and peak > total * rules['warn_percent'] / 100.0:
            warnings.append(
                f'所选模型单次预计约 {peak / 1024:.1f} GB 显存，超过本机显存（{total / 1024:.1f} GB）的 '
                f'{rules["warn_percent"]:g}%；可能 OOM。可换更小的模型（如 CT2 int8 精度档或 Whisper turbo）。')
        if peak is not None and peak > free - rules['reserve_mb']:
            warnings.append(
                f'当前显存空闲约 {free / 1024:.1f} GB，所选模型单次预计约 {peak / 1024:.1f} GB。'
                f'按预留 {rules["reserve_mb"]:g} MB 判断可能显存不足。请先关掉占显存的软件，'
                '或换更小的模型。')
        if len(models) > 1:
            notes.append('两种 ASR 是先后分 worker 加载的，不会同时占满显存；每次加载都会与其它显存占用竞争。')
    return {
        'gpu': gpu,
        'models': models,
        'peak_estimate_mb': peak,
        'tier_rules': rules,
        'warnings': warnings,
        'notes': notes,
        'sequential': True,
        'vram_only': True,
    }
