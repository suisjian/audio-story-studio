#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ASR worker: runs under the configured Python/ASR environment.

It loads one model and processes every queued job, avoiding a model reload per
file. It writes one result JSON per job and emits line-delimited JSON events on
stdout for the main application.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

Q_WEN_LANG = {
    'zh': 'Chinese', 'zh-cn': 'Chinese', 'zh-tw': 'Chinese', 'zh-hans': 'Chinese', 'zh-hant': 'Chinese',
    'en': 'English', 'ja': 'Japanese', 'ko': 'Korean', 'yue': 'Cantonese', 'de': 'German',
    'fr': 'French', 'es': 'Spanish', 'pt': 'Portuguese', 'it': 'Italian', 'ru': 'Russian',
    'ar': 'Arabic', 'tr': 'Turkish', 'hi': 'Hindi', 'vi': 'Vietnamese', 'th': 'Thai',
    'id': 'Indonesian', 'ms': 'Malay', 'nl': 'Dutch', 'sv': 'Swedish', 'da': 'Danish',
    'fi': 'Finnish', 'pl': 'Polish', 'cs': 'Czech', 'fil': 'Filipino', 'fa': 'Persian',
    'el': 'Greek', 'ro': 'Romanian', 'hu': 'Hungarian', 'mk': 'Macedonian',
}


def emit(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def _resolve_vram_device(torch, wanted, label):
    """Resolve a local ASR device.

    auto: use CUDA when available, otherwise CPU (an explicitly chosen mode).
    cuda: require CUDA and fail loudly if unavailable (no silent fallback).
    cpu: use CPU.
    """
    want = str(wanted or 'auto').strip().lower()
    if want == 'cpu':
        return 'cpu'
    if torch.cuda.is_available():
        return want if want.startswith('cuda') else 'cuda'
    if want == 'auto':
        return 'cpu'
    raise RuntimeError(
        label + ' 配置为使用显存，但当前 ASR 环境没有可用的 CUDA 设备。'
        '请检查显卡驱动/CUDA，或在设置 → ASR 里把运行设备改为“自动”或 CPU（会很慢）。')


def _cuda_mem_mb(torch):
    try:
        free, total = torch.cuda.mem_get_info()
        alloc = torch.cuda.memory_allocated()
        return {'vram_free_mb': round(free / 1048576), 'vram_total_mb': round(total / 1048576),
                'vram_allocated_mb': round(alloc / 1048576)}
    except Exception:
        return {}


def _load_whisper(cfg):
    import whisper
    import torch
    path = cfg.get('whisper_model_path') or 'large-v3'
    device = _resolve_vram_device(torch, cfg.get('whisper_device'), 'Whisper')
    if device != 'cpu':
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    try:
        model = whisper.load_model(path, device=device)
    except Exception as e:
        raise RuntimeError('Whisper 加载失败（若为显存不足，请降低并行/关闭占显存程序）：' + str(e))
    actual = device
    try:
        actual = str(next(model.parameters()).device)
    except Exception:
        pass
    if device != 'cpu' and not actual.startswith('cuda'):
        raise RuntimeError('Whisper 未加载到显存（实际设备: %s）；已禁止继续使用系统内存。' % actual)
    out = {'model': model, 'device': actual, 'torch': torch}
    out.update(_cuda_mem_mb(torch))
    return out


CHUNK_SECONDS = 120.0


def _load_audio_array(path, backend):
    if backend == 'whisper':
        import whisper
        return whisper.load_audio(path)
    from faster_whisper.audio import decode_audio
    return decode_audio(path, sampling_rate=16000)


def _chunk_bounds(audio, sr=16000, chunk=CHUNK_SECONDS, search=3.0):
    """Split into ~chunk-second pieces, cutting at the quietest nearby point so
    words are not sliced mid-utterance.  Deterministic for the same audio."""
    import numpy as np
    n = len(audio)
    dur = n / float(sr)
    if dur <= chunk:
        return [(0, n)]
    bounds = [0]
    t = chunk
    step = int(sr * 0.2)
    w = int(sr * 0.2)
    while t < dur - 1.0:
        lo = max(bounds[-1] + sr, int((t - search) * sr))
        hi = min(n - sr, int((t + search) * sr))
        if hi <= lo + step:
            cut = int(t * sr)
        else:
            cs = list(range(lo, hi, step))
            en = [float(np.abs(audio[c:c + w]).mean()) for c in cs]
            cut = cs[int(np.argmin(en))]
        cut = max(bounds[-1] + sr, min(cut, n - sr))
        bounds.append(cut)
        t = cut / float(sr) + chunk
    bounds.append(n)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _parts_path(out):
    return Path(str(out) + '.parts.json')


def _load_parts(out, bounds):
    try:
        d = json.loads(_parts_path(out).read_text(encoding='utf-8'))
        if d.get('bounds') == [list(b) for b in bounds]:
            return ({str(k): v for k, v in (d.get('chunks') or {}).items()},
                    (d.get('detected') or None))
    except Exception:
        pass
    return {}, None


def _save_parts(out, bounds, chunks, detected=None):
    try:
        p = _parts_path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps({'bounds': [list(b) for b in bounds], 'chunks': chunks, 'detected': detected}, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


def _drop_parts(out):
    try:
        _parts_path(out).unlink(missing_ok=True)
    except Exception:
        pass


def _run_whisper(job, cfg, ctx):
    model = ctx['model']
    device = ctx['device']
    lang = cfg.get('language') or 'auto'
    kwargs = dict(
        verbose=False,
        fp16=(device == 'cuda'),
        condition_on_previous_text=False,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        # Segment-level timestamps only: word-level DTW alignment is the main
        # slowdown (and falls back to a slow path without Triton).  Subtitles,
        # review windows and chunk cuts all use segment times, so words are unused.
        word_timestamps=False,
    )
    if lang and lang != 'auto':
        kwargs['language'] = lang
    prompt = cfg.get('initial_prompt') or job.get('initial_prompt') or ''
    if prompt:
        kwargs['initial_prompt'] = prompt
    t0 = time.time()
    # Chunked + checkpointed: each ~120s piece (cut at silence) is saved as soon
    # as it finishes, so an interrupted run resumes from the last finished piece
    # instead of re-transcribing the whole file from zero.
    audio = _load_audio_array(job['audio'], 'whisper')
    bounds = _chunk_bounds(audio)
    chunks, detected = _load_parts(job['out'], bounds)
    for i, (s, e) in enumerate(bounds):
        if str(i) in chunks:
            continue
        res = model.transcribe(audio[s:e], **kwargs)
        if detected is None:
            detected = res.get('language')
        off = s / 16000.0
        segs = []
        for sg in res.get('segments', []):
            text = str(sg.get('text') or '').strip()
            if not text:
                continue
            seg = {
                'start': round(off + float(sg.get('start', 0.0)), 3),
                'end': round(off + float(sg.get('end', 0.0)), 3),
                'text': text,
                'avg_logprob': sg.get('avg_logprob'),
                'no_speech_prob': sg.get('no_speech_prob'),
            }
            segs.append(seg)
        chunks[str(i)] = segs
        _save_parts(job['out'], bounds, chunks, detected)
    segments = []
    texts = []
    for i in range(len(bounds)):
        for seg in chunks.get(str(i), []):
            segments.append(seg)
            texts.append(seg['text'])
    _drop_parts(job['out'])
    return {
        'backend': 'whisper',
        'model': cfg.get('whisper_model_path') or 'large-v3',
        'language': detected or lang,
        'text': ''.join(texts),
        'segments': segments,
        'elapsed': round(time.time() - t0, 1),
        'chunks': len(bounds),
    }




def _fw_add_dll_dirs():
    """Make PyAV's bundled DLLs discoverable before importing faster_whisper."""
    try:
        for p in list(sys.path):
            if not p:
                continue
            cand = Path(p) / 'av.libs'
            if cand.is_dir():
                try:
                    os.add_dll_directory(str(cand))
                except Exception:
                    pass
    except Exception:
        pass


def _resolve_fw_device(wanted, label):
    try:
        import ctranslate2
        cuda_ok = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_ok = False
    want = str(wanted or 'auto').strip().lower()
    if want == 'cpu':
        return 'cpu'
    if cuda_ok:
        return want if want.startswith('cuda') else 'cuda'
    if want == 'auto':
        return 'cpu'
    raise RuntimeError(
        label + ' 配置为使用 CUDA 显存，但当前环境没有可用的 CUDA 设备。'
        '请检查显卡驱动/CUDA，或在设置 → ASR 里把运行设备改为“自动”或 CPU。')


def _select_fw_compute(device, requested):
    try:
        import ctranslate2
        supported = ctranslate2.get_supported_compute_types('cuda' if device != 'cpu' else 'cpu')
    except Exception:
        return 'float16' if device != 'cpu' else 'int8'
    req = str(requested or 'auto').strip().lower()
    if req and req != 'auto' and req in supported:
        return req
    pref = ['bfloat16', 'float16', 'int8_bfloat16', 'int8_float16', 'int8_float32', 'int8', 'float32']
    for ct in pref:
        if ct in supported:
            return ct
    return 'float16' if device != 'cpu' else 'int8'


def _load_faster_whisper(cfg):
    _fw_add_dll_dirs()
    from faster_whisper import WhisperModel
    path = str(cfg.get('fw_model_path') or '')
    if not path:
        raise RuntimeError('faster-whisper 模型目录未配置')
    device = _resolve_fw_device(cfg.get('fw_device'), 'faster-whisper')
    compute = _select_fw_compute(device, cfg.get('fw_compute_type'))
    try:
        model = WhisperModel(path, device=device, compute_type=compute, local_files_only=True)
    except Exception as e:
        raise RuntimeError('faster-whisper 模型加载失败（模型目录: %s，设备: %s，精度: %s）：%s' % (path, device, compute, e))
    out = {'model': model, 'device': device, 'compute_type': compute}
    if device != 'cpu':
        try:
            import torch
            out.update(_cuda_mem_mb(torch))
        except Exception:
            pass
    return out


def _run_faster_whisper(job, cfg, ctx):
    model = ctx['model']
    lang = cfg.get('language') or 'auto'
    task = str(cfg.get('fw_task') or 'transcribe')
    kwargs = dict(
        beam_size=int(cfg.get('fw_beam_size') or 1),
        best_of=1,
        condition_on_previous_text=False,
        vad_filter=bool(cfg.get('fw_vad_filter', False)),
        word_timestamps=False,
    )
    if lang and lang != 'auto':
        kwargs['language'] = lang
    prompt = cfg.get('initial_prompt') or job.get('initial_prompt') or ''
    if prompt:
        kwargs['initial_prompt'] = prompt
    t0 = time.time()
    audio = _load_audio_array(job['audio'], 'faster_whisper')
    bounds = _chunk_bounds(audio)
    chunks, detected = _load_parts(job['out'], bounds)
    for i, (s, e) in enumerate(bounds):
        if str(i) in chunks:
            continue
        seg_iter, info = model.transcribe(audio[s:e], task=task, **kwargs)
        if detected is None:
            detected = str(getattr(info, 'language', '') or '')
        off = s / 16000.0
        rows = []
        for sg in seg_iter:
            text = str(getattr(sg, 'text', '') or '').strip()
            if not text:
                continue
            try:
                st = round(off + float(getattr(sg, 'start', 0.0)), 3)
                en = round(off + float(getattr(sg, 'end', st)), 3)
            except Exception:
                continue
            rows.append({'start': st, 'end': en, 'text': text})
        chunks[str(i)] = rows
        _save_parts(job['out'], bounds, chunks, detected)
    segments = []
    texts = []
    for i in range(len(bounds)):
        for seg in chunks.get(str(i), []):
            segments.append(seg)
            texts.append(seg['text'])
    _drop_parts(job['out'])
    return {
        'backend': 'faster_whisper',
        'model': str(cfg.get('fw_model_path') or ''),
        'language': detected or lang,
        'text': ''.join(texts),
        'segments': segments,
        'elapsed': round(time.time() - t0, 1),
        'task': task,
        'compute_type': ctx.get('compute_type'),
        'chunks': len(bounds),
    }


def _load_qwen(cfg):
    import torch
    from qwen_asr import Qwen3ASRModel
    path = cfg.get('qwen_asr_dir')
    aligner = cfg.get('qwen_aligner_dir') or None
    if not path:
        raise RuntimeError('qwen_asr_dir 未配置')
    want = str(cfg.get('qwen_device') or 'cuda').strip().lower()
    device = _resolve_vram_device(torch, want, 'Qwen3-ASR')
    if device != 'cpu':
        device = device if device.startswith('cuda:') else 'cuda:0'
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    kw = {'max_inference_batch_size': int(cfg.get('qwen_batch_size') or 8), 'max_new_tokens': int(cfg.get('qwen_max_new_tokens') or 512)}
    aligner_kw = None
    if device != 'cpu':
        # Without device_map PyTorch/Transformers loads these models into system
        # RAM (float32) and inference runs on CPU. Put them on VRAM just like
        # Whisper: bf16 on supported cards (RTX 50 series), fp16 otherwise.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kw.update({'device_map': device, 'dtype': dtype})
        aligner_kw = {'device_map': device, 'dtype': dtype}
    try:
        model = Qwen3ASRModel.from_pretrained(path, forced_aligner=aligner,
                                              forced_aligner_kwargs=aligner_kw, **kw)
    except Exception as e:
        raise RuntimeError('Qwen3-ASR 加载失败（若为显存不足，请降低 qwen_batch_size / 关闭占显存程序）：' + str(e))
    out = {'model': model, 'device': device}
    out.update(_cuda_mem_mb(torch))
    return out


def _run_qwen(job, cfg, ctx):
    model = ctx['model']
    lang = cfg.get('language') or 'auto'
    qlang = Q_WEN_LANG.get(str(lang).lower()) if lang and lang != 'auto' else None
    use_ts = bool(cfg.get('qwen_aligner_dir'))
    t0 = time.time()
    results = model.transcribe(job['audio'], context=cfg.get('initial_prompt') or '', language=qlang,
                               return_time_stamps=use_ts)
    if not results:
        raise RuntimeError('Qwen3-ASR 返回空结果')
    r = results[0]
    items = []
    ts = getattr(r, 'time_stamps', None)
    if ts is not None:
        for it in getattr(ts, 'items', []) or []:
            txt = str(getattr(it, 'text', '') or '')
            if not txt:
                continue
            try:
                items.append({'text': txt, 'start': round(float(getattr(it, 'start_time', 0.0)), 3),
                              'end': round(float(getattr(it, 'end_time', 0.0)), 3)})
            except Exception:
                pass
    return {
        'backend': 'qwen3',
        'model': str(cfg.get('qwen_asr_dir') or ''),
        'language': str(getattr(r, 'language', '') or ''),
        'text': str(getattr(r, 'text', '') or ''),
        'items': items,
        'used_aligner': bool(items),
        'elapsed': round(time.time() - t0, 1),
    }


def _gpu_used_mb():
    try:
        cp = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=5)
        return int(cp.stdout.strip().splitlines()[0])
    except Exception:
        return None


class _VramMonitor:
    """Sample whole-GPU used memory; peak-minus-baseline approximates this worker's
    model+activation footprint (same method used for the manual calibration)."""

    def __init__(self):
        self.baseline = _gpu_used_mb()
        self.peak = self.baseline or 0
        self._stop = threading.Event()
        self._t = None

    def start(self):
        if self.baseline is None:
            return
        def loop():
            while not self._stop.is_set():
                v = _gpu_used_mb()
                if v is not None and v > self.peak:
                    self.peak = v
                self._stop.wait(0.3)
        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2)

    def delta(self):
        if self.baseline is None:
            return None
        return max(0, self.peak - self.baseline)


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--paths', default=os.environ.get('STORY_ASR_PATHS', '[]'))
    args = ap.parse_args()
    try:
        paths = json.loads(args.paths)
        # First entries are prepended (in the given order) so a chosen torch /
        # transformers / Pillow build wins. The LAST entry is appended as a
        # fallback: pyVideoTrans appcode contains stdlib .pyc files compiled by
        # another Python build and must not shadow this interpreter's stdlib.
        if len(paths) > 1:
            for p in reversed(paths[:-1]):
                if p and p not in sys.path:
                    sys.path.insert(0, p)
            if paths[-1] and paths[-1] not in sys.path:
                sys.path.append(paths[-1])
        else:
            for p in paths:
                if p and p not in sys.path:
                    sys.path.append(p)
    except Exception as e:
        emit(event='fatal', error='bad STORY_ASR_PATHS: ' + repr(e))
        return 2

    m = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    backend = m.get('backend')
    cfg = m.get('config') or {}
    jobs = m.get('jobs') or []
    mon = _VramMonitor()
    mon.start()
    try:
        if backend == 'whisper':
            ctx = _load_whisper(cfg)
            loaded_name = cfg.get('whisper_model_path') or 'large-v3'
        elif backend == 'qwen3':
            ctx = _load_qwen(cfg)
            loaded_name = cfg.get('qwen_asr_dir')
        elif backend == 'faster_whisper':
            ctx = _load_faster_whisper(cfg)
            loaded_name = cfg.get('fw_model_path')
        else:
            emit(event='fatal', error='unknown backend: ' + str(backend))
            return 2
        emit(event='loaded', backend=backend, model=str(loaded_name), device=str(ctx.get('device') or ''),
             compute_type=str(ctx.get('compute_type') or ''))
    except Exception as e:
        emit(event='fatal', backend=backend, error=str(e), traceback=traceback.format_exc()[-3000:])
        return 3

    for job in jobs:
        jid = str(job.get('id'))
        out = job.get('out')
        if not out:
            continue
        emit(event='job_start', id=jid)
        try:
            if backend == 'whisper':
                result = _run_whisper(job, cfg, ctx)
            elif backend == 'faster_whisper':
                result = _run_faster_whisper(job, cfg, ctx)
            else:
                result = _run_qwen(job, cfg, ctx)
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            emit(event='job_done', id=jid, out=out, segments=len(result.get('segments', []) or result.get('items', []) or []))
        except Exception as e:
            emit(event='job_error', id=jid, error=str(e), traceback=traceback.format_exc()[-2000:])
    mon.stop()
    delta = mon.delta()
    if delta:
        emit(event='vram_peak', engine=m.get('engine'), backend=backend,
             compute_type=str(ctx.get('compute_type') or ''), peak_delta_mb=int(delta))
    emit(event='complete', backend=backend)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
