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


def _load_whisper(cfg):
    import whisper
    import torch
    path = cfg.get('whisper_model_path') or 'large-v3'
    device = cfg.get('whisper_device') or 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    model = whisper.load_model(path, device=device)
    return {'model': model, 'device': device, 'torch': torch}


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


def _load_qwen(cfg):
    import torch
    from qwen_asr import Qwen3ASRModel
    path = cfg.get('qwen_asr_dir')
    aligner = cfg.get('qwen_aligner_dir') or None
    if not path:
        raise RuntimeError('qwen_asr_dir 未配置')
    want = str(cfg.get('qwen_device') or 'cuda').strip().lower()
    device = 'cpu'
    if want and want != 'cpu' and torch.cuda.is_available():
        device = want if want.startswith('cuda:') else 'cuda:0'
    kw = {'max_inference_batch_size': int(cfg.get('qwen_batch_size') or 8), 'max_new_tokens': int(cfg.get('qwen_max_new_tokens') or 512)}
    aligner_kw = None
    if device != 'cpu':
        # Without device_map PyTorch/Transformers loads these models into system
        # RAM (float32) and inference runs on CPU. Put them on VRAM just like
        # Whisper: bf16 on supported cards (RTX 50 series), fp16 otherwise.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kw.update({'device_map': device, 'dtype': dtype})
        aligner_kw = {'device_map': device, 'dtype': dtype}
    model = Qwen3ASRModel.from_pretrained(path, forced_aligner=aligner,
                                          forced_aligner_kwargs=aligner_kw, **kw)
    return {'model': model, 'device': device}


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
        else:
            emit(event='fatal', error='unknown backend: ' + str(backend))
            return 2
        emit(event='loaded', backend=backend, model=str(loaded_name), device=str(ctx.get('device') or ''))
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
