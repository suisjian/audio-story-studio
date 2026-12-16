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
import sys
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
        word_timestamps=True,
    )
    if lang and lang != 'auto':
        kwargs['language'] = lang
    prompt = cfg.get('initial_prompt') or job.get('initial_prompt') or ''
    if prompt:
        kwargs['initial_prompt'] = prompt
    audio = job['audio']
    t0 = time.time()
    result = model.transcribe(audio, **kwargs)
    segments = []
    texts = []
    for s in result.get('segments', []):
        text = str(s.get('text') or '').strip()
        if not text:
            continue
        seg = {
            'start': round(float(s.get('start', 0.0)), 3),
            'end': round(float(s.get('end', 0.0)), 3),
            'text': text,
            'avg_logprob': s.get('avg_logprob'),
            'no_speech_prob': s.get('no_speech_prob'),
        }
        words = []
        for w in s.get('words') or []:
            try:
                words.append({'word': str(w.get('word') or ''), 'start': round(float(w.get('start', 0.0)), 3),
                              'end': round(float(w.get('end', 0.0)), 3),
                              'probability': w.get('probability')})
            except Exception:
                pass
        if words:
            seg['words'] = words
        segments.append(seg)
        texts.append(text)
    return {
        'backend': 'whisper',
        'model': cfg.get('whisper_model_path') or 'large-v3',
        'language': result.get('language') or lang,
        'text': ''.join(texts),
        'segments': segments,
        'elapsed': round(time.time() - t0, 1),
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
    seg_iter, info = model.transcribe(job['audio'], task=task, **kwargs)
    rows = []
    texts = []
    for s in seg_iter:
        text = str(getattr(s, 'text', '') or '').strip()
        if not text:
            continue
        try:
            st = round(float(getattr(s, 'start', 0.0)), 3)
            en = round(float(getattr(s, 'end', st)), 3)
        except Exception:
            continue
        rows.append({'start': st, 'end': en, 'text': text})
        texts.append(text)
    return {
        'backend': 'faster_whisper',
        'model': str(cfg.get('fw_model_path') or ''),
        'language': str(getattr(info, 'language', '') or lang),
        'text': ''.join(texts),
        'segments': rows,
        'elapsed': round(time.time() - t0, 1),
        'task': task,
        'compute_type': ctx.get('compute_type'),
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
    emit(event='complete', backend=backend)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
