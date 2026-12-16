from __future__ import annotations

"""VRAM capacity hints for ASR models.

ASR workers are now required to load on CUDA VRAM unless CPU is explicitly
chosen.  Physical VRAM cannot be enlarged, so this module estimates whether the
current model choice can fit and warns before a run.
"""

import subprocess
from pathlib import Path
from typing import Any

from . import asr_models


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
    if backend == 'whisper':
        w = _file_mb(m.get('path') or '')
        if w <= 0:
            return None
        # weights + decoder/beam/word-timestamp activations + CUDA context
        return int(round(w * 1.05 + 900))
    if backend == 'qwen3':
        w = _qwen_weights_mb(m.get('path') or '')
        a = _qwen_weights_mb(settings.get('qwen_aligner_dir') or '') if settings.get('qwen_aligner_dir') else 0.0
        if w <= 0:
            return None
        try:
            bs = max(1, min(8, int(settings.get('qwen_batch_size') or 4)))
        except Exception:
            bs = 4
        return int(round((w + a) * 1.02 + 1300 + bs * 160))
    return None


def _tier(mb: int | None) -> str:
    if mb is None:
        return '未知'
    if mb <= 4500:
        return '轻'
    if mb <= 8000:
        return '中'
    return '重'


def preflight(settings: dict[str, Any], engines: list[str] | None = None) -> dict[str, Any]:
    """Return GPU snapshot, per-model estimates and human-readable warnings."""
    from . import config
    if engines is None:
        ids = asr_models.engine_ids(settings)
        engines = [e for e in (settings.get('asr_engines') or []) if e in ids]
    gpu = gpu_info()
    models: list[dict[str, Any]] = []
    seen = set()
    for e in engines:
        if e in seen:
            continue
        seen.add(e)
        m = asr_models.get_model(e, settings) or {}
        est = estimate_model_vram(e, settings)
        models.append({'engine': e, 'label': m.get('label') or e,
                       'backend': m.get('backend') or '', 'estimate_mb': est, 'tier': _tier(est)})
    warnings: list[str] = []
    notes: list[str] = []
    estimates = [m['estimate_mb'] for m in models if m.get('estimate_mb') is not None]
    peak = max(estimates) if estimates else None
    if gpu is None:
        warnings.append('未检测到 NVIDIA 显卡 / nvidia-smi。ASR 已禁止静默退回系统内存（CPU）：'
                        'GPU 加载会直接报错并提示；如确实想用 CPU，请到设置 → 高级里明确选择 CPU。')
    else:
        total = int(gpu.get('total_mb') or 0)
        free = int(gpu.get('free_mb') or 0)
        if peak is not None and total and peak > total * 0.9:
            warnings.append(
                f'所选模型单次预计约 {peak / 1024:.1f} GB 显存，已超过本机显存（{total / 1024:.1f} GB）的 90%；'
                '可能 OOM。请换用轻档模型或减少单次并行。')
        if peak is not None and peak > free - 512:
            warnings.append(
                f'当前显存空闲约 {free / 1024:.1f} GB，所选模型单次预计约 {peak / 1024:.1f} GB。'
                '请先关掉占用显存的软件，或降低 Qwen3 显存批大小（qwen_batch_size）/ 换轻档模型；'
                '否则可能显存不足。')
        if len(models) > 1:
            notes.append('两种 ASR 是先后分 worker 加载的，不会同时占满显存；每次加载都会与其它显存占用竞争。')
    return {
        'gpu': gpu,
        'models': models,
        'peak_estimate_mb': peak,
        'warnings': warnings,
        'notes': notes,
        'sequential': True,
        'vram_only': True,
    }
