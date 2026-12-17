"""海南鸡饭 v2 (ChickenRice) local ja->zh direct translation model.

Used as the independent comparison candidate for the "字幕校对" cards (and by
ASR verification when selected as a secondary ASR engine).  It is no longer a
"翻译方式" (translation_provider) option.

The CT2 Whisper-style translation model works on audio (task=translate) and
returns Chinese segments with timestamps.  We run it with faster-whisper in a
subprocess (the main app's Python cannot import ctranslate2) and align the
translated segments to the consensus subtitle cues by time overlap.  Text is
split proportionally to the overlap duration, so one long translated segment
can cover several short original cues.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable

from . import asr_models


def find_model(settings: dict[str, Any]) -> dict[str, Any] | None:
    return asr_models.chickenrice_model(settings)


def _split_by_weights(text: str, weights: list[float]) -> list[str]:
    """Split text into len(weights) chunks proportionally to weights.

    Prefer cutting right after punctuation near the proportional boundary.
    """
    text = str(text or '')
    n = len(text)
    if not weights:
        return []
    if len(weights) == 1 or n == 0:
        return [text] + [''] * (len(weights) - 1)
    total = sum(weights) or 1.0
    boundaries: list[int] = []
    cum = 0.0
    prev = 0
    punct = set('。！？!?，,、；;：:… \n\t')
    for w in weights[:-1]:
        cum += w
        target = int(round(n * cum / total))
        best = None
        span = max(2, min(12, n // 8))
        for d in range(span + 1):
            for cand in (target + d, target - d):
                if prev < cand < n and text[cand - 1] in punct:
                    best = cand
                    break
            if best is not None:
                break
        b = best if best is not None else max(prev, min(n, target))
        boundaries.append(b)
        prev = b
    out = []
    last = 0
    for b in boundaries + [n]:
        out.append(text[last:b].strip())
        last = b
    return out


def align_translation_segments(cues: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Align Chinese translated segments (with timestamps) to original cues."""
    n = len(cues)
    pieces: list[list[str]] = [[] for _ in range(n)]
    if not n:
        return []
    parsed: list[tuple[float, float, str]] = []
    for s in segments or []:
        text = str(s.get('text') or '').strip()
        if not text:
            continue
        try:
            a = float(s.get('start', 0.0))
            b = float(s.get('end', a))
        except Exception:
            continue
        if b <= a:
            b = a + 0.1
        parsed.append((a, b, text))
    parsed.sort(key=lambda x: x[0])

    for a, b, text in parsed:
        overlaps: list[tuple[int, float]] = []
        for i, c in enumerate(cues):
            try:
                cs = float(c.get('start', 0.0))
                ce = float(c.get('end', cs))
            except Exception:
                continue
            ov = min(b, ce) - max(a, cs)
            if ov > 0:
                overlaps.append((i, ov))
        if not overlaps:
            # No overlap: attach to the nearest cue by midpoint distance.
            mid = (a + b) / 2.0
            best_i = 0
            best_d = None
            for i, c in enumerate(cues):
                try:
                    cm = (float(c.get('start', 0.0)) + float(c.get('end', 0.0))) / 2.0
                except Exception:
                    continue
                d = abs(cm - mid)
                if best_d is None or d < best_d:
                    best_d, best_i = d, i
            if best_d is not None and best_d <= 8.0:
                pieces[best_i].append(text)
            continue
        overlaps.sort(key=lambda x: x[0])
        weights = [ov for _, ov in overlaps]
        chunks = _split_by_weights(text, weights)
        for k, (i, _ov) in enumerate(overlaps):
            part = chunks[k] if k < len(chunks) else ''
            if part:
                pieces[i].append(part)

    result: list[dict[str, Any]] = []
    for i, c in enumerate(cues):
        text = ''.join(pieces[i]).strip()
        if not text:
            # Fallback: copy the nearest translated segment if it is close.
            try:
                cm = (float(c.get('start', 0.0)) + float(c.get('end', 0.0))) / 2.0
            except Exception:
                cm = 0.0
            best = None
            best_d = None
            for a, b, t in parsed:
                d = abs((a + b) / 2.0 - cm)
                if best_d is None or d < best_d:
                    best_d, best = d, (a, b, t)
            if best is not None and best_d is not None and best_d <= 4.0:
                text = best[2]
        result.append({
            'start': c.get('start', 0),
            'end': c.get('end', 0),
            'text': text,
            'original': c.get('text', ''),
        })
    return result


def translate_cues(cues: list[dict[str, Any]], settings: dict[str, Any], audio_path: str,
                   progress: Callable[[int, int], None] | None = None,
                   log: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Run ChickenRice v2 on the prepared audio and align its Chinese to cues."""
    if not cues:
        return []
    model = find_model(settings)
    if not model:
        raise RuntimeError('未找到海南鸡饭 v2 本地直译模型（models\\whisper-large-v2-translate-zh-v0.2-st-ct2）')
    from .asr_runner import run_engine
    errs: list[str] = []

    def on_event(ev: dict[str, Any]) -> None:
        if ev.get('event') == 'fatal':
            errs.append(str(ev.get('error') or 'faster-whisper worker 启动失败'))
        elif ev.get('event') == 'loaded' and log:
            log('海南鸡饭 v2 直译模型已载入: %s [%s]' % (ev.get('model'), ev.get('device')))

    with tempfile.TemporaryDirectory(prefix='ass_chickenrice_') as td:
        out = Path(td) / 'translation.json'
        jobs = [{'id': 'translate', 'audio': str(audio_path), 'out': str(out)}]
        rc = run_engine('chickenrice-translate', model['id'], jobs, settings, Path(td) / 'manifests',
                        on_event=on_event, log=log)
        if not out.exists() or out.stat().st_size < 2:
            raise RuntimeError(errs[0] if errs else ('海南鸡饭 v2 直译 worker 未生成结果（退出码 %s）' % rc))
        payload = json.loads(out.read_text(encoding='utf-8'))
    segments = payload.get('segments') or []
    if log:
        log('海南鸡饭 v2 直译完成：%s 段中文，对齐 %s 条原文字幕' % (len(segments), len(cues)))
    aligned = align_translation_segments(cues, segments)
    if progress:
        progress(1, 1)
    return aligned


def build_translation_compare(cues: list[dict[str, Any]], translated: list[dict[str, Any]],
                              direct: list[dict[str, Any]], *, translated_provider: str = '',
                              direct_model: str = '', original_engine: str = '', original_label: str = '',
                              threshold: float = 0.5) -> dict[str, Any]:
    """Build the data for the two-sided "字幕校对" (original/translation cards).

    Each side shows an original-text card above a translation card:
    * ASR side: original Japanese text (ASR) + text translation;
    * ChickenRice side: original card is a placeholder (the model emits no
      source transcript) + its direct Chinese output.
    """
    import difflib
    from .consensus import normalize_for_match

    n = len(cues)
    items: list[dict[str, Any]] = []
    flagged = 0
    for i in range(n):
        c = cues[i] if i < len(cues) else {}
        tr = translated[i] if i < len(translated) else {}
        dr = direct[i] if i < len(direct) else {}
        ta = str(tr.get('text') or '').strip()
        da = str(dr.get('text') or '').strip()
        na = normalize_for_match(ta)
        nb = normalize_for_match(da)
        if not na and not nb:
            sim = 1.0
        elif not na or not nb:
            sim = 0.0
        elif na == nb:
            sim = 1.0
        else:
            sim = round(difflib.SequenceMatcher(None, na, nb, autojunk=False).ratio(), 3)
        different = sim < float(threshold)
        if different:
            flagged += 1
        items.append({
            'id': i + 1,
            'start': c.get('start', 0), 'end': c.get('end', 0),
            'original': str(c.get('text') or '').strip(),
            'translated': ta,
            'chickenrice': da,
            'similarity': sim,
            'different': different,
        })
    return {
        'schema': 1,
        'threshold': float(threshold),
        'translated_provider': translated_provider,
        'original_engine': original_engine,
        'original_label': original_label,
        'direct_model': direct_model,
        'stats': {'total': n, 'low_similarity': flagged},
        'items': items,
    }


def save_translation_compare(group_dir: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(group_dir) / 'translation_compare.json'
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return p
