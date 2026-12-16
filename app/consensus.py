from __future__ import annotations

"""Dual-ASR consensus at the source-language level.

Primary transcript gives the timeline anchor.  We align the normalized
character streams of both engines, then compare primary segments against the
corresponding secondary text.  Agreement is accepted; differences are flagged
for review instead of pretending a majority vote is ground truth.
"""

import difflib
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from .subtitles import make_srt


def normalize_for_match(text: str) -> str:
    s = unicodedata.normalize('NFKC', text or '').lower()
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ('P', 'Z', 'C'):
            continue
        out.append(ch)
    return ''.join(out)


def _split_qwen_text(text: str, duration: float) -> list[dict[str, Any]]:
    # Fallback when no aligner items exist: split sentences and allocate time by length.
    parts = [p.strip() for p in re.split(r'(?<=[。！？!?…])', text or '') if p.strip()]
    if not parts:
        return [{'start': 0.0, 'end': max(0.1, duration), 'text': (text or '').strip(), 'approx_time': True}] if (text or '').strip() else []
    total = sum(max(1, len(p)) for p in parts)
    cur = 0.0
    out = []
    for p in parts:
        ln = max(0.2, duration * max(1, len(p)) / total)
        out.append({'start': round(cur, 3), 'end': round(min(duration, cur + ln), 3), 'text': p, 'approx_time': True})
        cur += ln
    return out


def _units_from_qwen(payload: dict[str, Any], duration: float) -> list[dict[str, Any]]:
    items = payload.get('items') or []
    if not items:
        return _split_qwen_text(str(payload.get('text') or ''), duration)
    units: list[dict[str, Any]] = []
    cur_text = ''
    cur_start: float | None = None
    cur_end: float | None = None
    prev_end: float | None = None
    for it in items:
        t = str(it.get('text') or '')
        try:
            s = float(it.get('start', 0.0))
            e = float(it.get('end', s))
        except Exception:
            continue
        if cur_start is None:
            cur_start = s
        cur_end = e
        cur_text += t
        gap = (s - prev_end) if prev_end is not None else 0.0
        ends_sentence = bool(re.search(r'[。！？!?…\n]', t))
        too_long = len(cur_text) >= 120 or (cur_end - cur_start) >= 18.0
        if ends_sentence or gap > 0.9 or too_long:
            txt = cur_text.strip()
            if txt:
                units.append({'start': cur_start, 'end': cur_end, 'text': txt})
            cur_text = ''
            cur_start = None
            cur_end = None
        prev_end = e
    if cur_text.strip() and cur_start is not None:
        units.append({'start': cur_start, 'end': cur_end if cur_end is not None else cur_start, 'text': cur_text.strip()})
    return units


def units_for_engine(payload: dict[str, Any], engine: str, duration: float) -> list[dict[str, Any]]:
    # Custom discovered models keep their underlying backend kind in payload['backend'].
    backend = str(payload.get('backend') or '').strip().lower()
    if backend not in ('qwen3', 'whisper', 'faster_whisper'):
        backend = 'qwen3' if engine == 'qwen3' else 'whisper'
    if backend == 'qwen3':
        return _units_from_qwen(payload, duration)
    units: list[dict[str, Any]] = []
    for s in payload.get('segments') or []:
        text = str(s.get('text') or '').strip()
        if not text:
            continue
        try:
            st = max(0.0, float(s.get('start', 0.0)))
            en = max(st + 0.05, float(s.get('end', st + 0.05)))
        except Exception:
            continue
        u = {'start': st, 'end': en, 'text': text}
        for k in ('avg_logprob', 'no_speech_prob'):
            if k in s:
                u[k] = s[k]
        units.append(u)
    return units


def _index_units(units: list[dict[str, Any]]) -> tuple[str, list[tuple[int, int]]]:
    parts = []
    spans = []
    pos = 0
    for u in units:
        n = normalize_for_match(u['text'])
        parts.append(n)
        spans.append((pos, pos + len(n)))
        pos += len(n)
    return ''.join(parts), spans


def _overlap_secondary_text(units: list[dict[str, Any]], start: float, end: float) -> str:
    parts = []
    for u in units:
        ov = min(end, u['end']) - max(start, u['start'])
        if ov > 0:
            parts.append(u['text'])
    if parts:
        return ' '.join(parts)
    # nearest unit by midpoint
    if not units:
        return ''
    mid = (start + end) / 2
    nearest = min(units, key=lambda u: abs(((u['start'] + u['end']) / 2) - mid))
    return nearest['text']


def apply_review_policy(consensus: dict[str, Any], review_threshold: float = 0.5) -> dict[str, Any]:
    """Keep only high-suspicion conflicts for manual review.

    agree / minor (small edits) / weak conflicts and secondary-only fragments are
    auto-accepted (primary text, or ignored for secondary-only) instead of
    bothering the user with hundreds of tiny cards. Existing manual decisions are
    never overwritten.
    """
    units = consensus.get('units') or []
    threshold = float(review_threshold if review_threshold is not None else 0.5)
    for u in units:
        if u.get('reviewed'):
            continue
        kind = u.get('kind')
        if kind == 'conflict' and float(u.get('similarity') or 0.0) < threshold:
            u['needs_review'] = True
            u.pop('auto_resolved', None)
        else:
            u['needs_review'] = False
            if kind in ('minor', 'conflict'):
                u['auto_resolved'] = 'primary'
            elif kind == 'secondary_only':
                u['auto_resolved'] = 'ignored_secondary_only'
            else:
                u.pop('auto_resolved', None)
    stats = consensus.setdefault('stats', {})
    stats['unresolved'] = sum(1 for x in units if x.get('needs_review') and not x.get('reviewed'))
    stats['auto_accepted'] = sum(1 for x in units if x.get('auto_resolved') and not x.get('reviewed'))
    stats['review_threshold'] = threshold
    consensus['review_threshold'] = threshold
    consensus.setdefault('thresholds', {})['review'] = threshold
    return stats


def _best_secondary_span(secondary: list[dict[str, Any]], bn: str, bspans: list[tuple[int, int]],
                         target: str, lo: float, hi: float) -> tuple[float, float] | None:
    """Find the occurrence of target whose Whisper time range is nearest [lo, hi]."""
    if not target or not bn:
        return None
    pos = bn.find(target)
    best = None
    while pos >= 0:
        hits = [k for k, (s0, s1) in enumerate(bspans)
                if min(s1, pos + len(target)) > max(s0, pos)]
        if hits:
            ss = float(secondary[hits[0]].get('start') or 0.0)
            ee = float(secondary[hits[-1]].get('end') or ss)
            ov = max(0.0, min(ee, hi) - max(ss, lo))
            gap = 0.0 if ov > 0 else min(abs(lo - ee), abs(ss - hi))
            score = (0 if ov > 0 else 1, round(gap, 3), -round(ov, 3),
                     abs((ss + ee) / 2 - (lo + hi) / 2))
            if best is None or score < best[0]:
                best = (score, ss, ee)
        pos = bn.find(target, pos + 1)
    return (best[1], best[2]) if best else None


def _fill_review_windows(units: list[dict[str, Any]], secondary: list[dict[str, Any]],
                         duration: float) -> int:
    """Give each reviewable conflict a playback window that actually covers its text.

    Qwen3 ForcedAligner often returns zero-width/poor timestamps.  The same
    sentence in Whisper has a proper span, so widen the review window to the
    nearest matching Whisper span (union with the original range), plus a
    small text-length minimum.  Subtitle start/end stay untouched.
    """
    bn, bspans = _index_units(secondary) if secondary else ('', [])
    dur = float(duration or 0.0)
    done = 0
    for u in units:
        if not u.get('needs_review'):
            continue
        try:
            s = float(u.get('start') or 0.0)
            e = float(u.get('end') or s)
        except Exception:
            continue
        lo, hi = (s, e) if s <= e else (e, s)
        span = _best_secondary_span(secondary, bn, bspans,
                                    normalize_for_match(u.get('secondary_text') or ''), lo, hi)
        rs, re = lo, hi
        if span:
            rs = min(rs, span[0])
            re = max(re, span[1])
        text_len = max(len(str(u.get('primary_text') or '')), len(str(u.get('secondary_text') or '')))
        need = min(60.0, max(1.5, text_len / 6.0))
        if re - rs < need:
            re = rs + need
        rs = max(0.0, rs - 0.3)
        re = re + 0.3
        if dur > 0:
            re = min(dur, re)
        if re <= rs:
            re = min(dur if dur > 0 else rs + need + 0.6, rs + need + 0.6)
        u['review_start'] = round(rs, 3)
        u['review_end'] = round(re, 3)
        done += 1
    return done


def fill_review_windows(consensus: dict[str, Any], secondary_payload: dict[str, Any]) -> int:
    """Add review_start/review_end to reviewable units (for old consensus files)."""
    units = consensus.get('units') or []
    engine = consensus.get('secondary_engine') or 'whisper'
    sec = units_for_engine(secondary_payload, engine, float(consensus.get('duration') or 0.0))
    return _fill_review_windows(units, sec, float(consensus.get('duration') or 0.0))



def build_consensus(primary_payload: dict[str, Any], secondary_payload: dict[str, Any],
                    primary_engine: str, secondary_engine: str, duration: float,
                    accept: float = 0.92, minor: float = 0.72,
                    review_threshold: float = 0.5) -> dict[str, Any]:
    primary = units_for_engine(primary_payload, primary_engine, duration)
    secondary = units_for_engine(secondary_payload, secondary_engine, duration)
    if not primary:
        raise ValueError('主 ASR 没有输出任何文本，无法生成原文字幕')
    an, aspans = _index_units(primary)
    bn, bspans = _index_units(secondary)

    if an and bn:
        sm = difflib.SequenceMatcher(None, an, bn, autojunk=False)
        opcodes = sm.get_opcodes()
    else:
        opcodes = []

    units: list[dict[str, Any]] = []
    agree = minor_n = conflict_n = 0
    for i, u in enumerate(primary):
        a0, a1 = aspans[i]
        a_norm = an[a0:a1]
        if not normalize_for_match(u['text']):
            continue
        chunks: list[str] = []
        for tag, i1, i2, j1, j2 in opcodes:
            if i2 <= a0:
                continue
            if i1 >= a1:
                break
            lo, hi = max(i1, a0), min(i2, a1)
            if lo >= hi:
                continue
            if tag == 'equal':
                chunks.append(bn[j1 + (lo - i1): j1 + (hi - i1)])
            elif tag == 'replace':
                if i2 > i1 and j2 > j1:
                    b0 = j1 + round((lo - i1) * (j2 - j1) / (i2 - i1))
                    b1 = j1 + round((hi - i1) * (j2 - j1) / (i2 - i1))
                    chunks.append(bn[b0:b1])
            elif tag == 'insert':
                if a0 < i1 < a1:
                    chunks.append(bn[j1:j2])
        b_norm = ''.join(chunks)
        if not b_norm:
            ratio = 0.0
        elif a_norm == b_norm:
            ratio = 1.0
        else:
            ratio = difflib.SequenceMatcher(None, a_norm, b_norm, autojunk=False).ratio()
        if ratio >= accept:
            kind = 'agree'
            agree += 1
        elif ratio >= minor:
            kind = 'minor'
            minor_n += 1
        else:
            kind = 'conflict'
            conflict_n += 1
        b_surface = _overlap_secondary_text(secondary, u['start'], u['end'])
        units.append({
            'id': f'u{len(units) + 1:04d}',
            'start': round(u['start'], 3), 'end': round(u['end'], 3),
            'kind': kind, 'similarity': round(ratio, 3),
            'primary_text': u['text'],
            'secondary_text': b_surface,
            'final_text': u['text'],
            'final_source': 'primary',
            'reviewed': False,
            'needs_review': kind != 'agree',
        })

    # Secondary characters that have no aligned primary counterpart become candidates.
    secondary_only = 0
    for tag, i1, i2, j1, j2 in opcodes:
        if tag != 'insert':
            continue
        lo, hi = j1, j2
        hit = [k for k, (s0, s1) in enumerate(bspans) if min(s1, hi) > max(s0, lo)]
        if not hit:
            continue
        st = secondary[hit[0]]['start']
        en = secondary[hit[-1]]['end']
        text = ''.join(secondary[k]['text'] for k in hit).strip()
        if not text:
            continue
        secondary_only += 1
        units.append({
            'id': f'x{secondary_only:04d}',
            'start': round(st, 3), 'end': round(en, 3),
            'kind': 'secondary_only', 'similarity': 0.0,
            'primary_text': '', 'secondary_text': text,
            'final_text': '', 'final_source': '',
            'reviewed': False, 'needs_review': True,
        })

    units.sort(key=lambda x: (x['start'], x['end']))
    total = len(units)
    unresolved = sum(1 for x in units if x['needs_review'] and not x['reviewed'])
    stats = {
        'total': total, 'agree': agree, 'minor': minor_n, 'conflict': conflict_n,
        'secondary_only': secondary_only, 'unresolved': unresolved,
        'agreement_rate': round((agree + 0.6 * minor_n) / max(1, total), 3),
        'primary_units': len(primary), 'secondary_units': len(secondary),
    }
    consensus = {
        'version': 1,
        'comparison_enabled': True,
        'primary_engine': primary_engine,
        'secondary_engine': secondary_engine,
        'thresholds': {'accept': accept, 'minor': minor},
        'duration': duration,
        'units': units,
        'stats': stats,
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
    }
    apply_review_policy(consensus, review_threshold)
    _fill_review_windows(units, secondary, duration)
    return consensus


def public_conflicts(consensus: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for u in consensus.get('units', []):
        if u.get('needs_review'):
            out.append({k: u.get(k) for k in ('id', 'start', 'end', 'review_start', 'review_end',
                                              'kind', 'similarity',
                                              'primary_text', 'secondary_text', 'final_text',
                                              'final_source', 'reviewed',
                                              'primary_text_zh', 'secondary_text_zh')})
    return out


def rebuild_stats(consensus: dict[str, Any]) -> dict[str, Any]:
    units = consensus.get('units', [])
    unresolved = sum(1 for x in units if x.get('needs_review') and not x.get('reviewed'))
    consensus.setdefault('stats', {})['unresolved'] = unresolved
    return consensus['stats']


def resolve_unit(consensus: dict[str, Any], unit_id: str, choice: str,
                 custom_text: str | None = None) -> dict[str, Any]:
    unit = next((u for u in consensus.get('units', []) if u.get('id') == unit_id), None)
    if unit is None:
        raise KeyError(unit_id)
    if choice in ('primary', 'a'):
        unit['final_text'] = unit.get('primary_text') or ''
        unit['final_source'] = 'primary'
    elif choice in ('secondary', 'b'):
        unit['final_text'] = unit.get('secondary_text') or ''
        unit['final_source'] = 'secondary'
    elif choice == 'custom':
        unit['final_text'] = (custom_text or '').strip()
        unit['final_source'] = 'custom'
    elif choice == 'drop':
        unit['final_text'] = ''
        unit['final_source'] = 'dropped'
    else:
        raise ValueError('choice 必须是 primary / secondary / custom / drop')
    unit['reviewed'] = True
    rebuild_stats(consensus)
    return unit


def apply_engine_to_conflicts(consensus: dict[str, Any], engine: str) -> int:
    """Use one ASR engine's text for every pending/confirmed reviewable conflict.

    This is the bulk version of resolve_unit: it clears the review queue so the
    caller can re-run translation/summary with the chosen subtitle text.
    """
    pe = consensus.get('primary_engine')
    se = consensus.get('secondary_engine')
    if engine == pe:
        field, source = 'primary_text', 'primary'
    elif engine == se:
        field, source = 'secondary_text', 'secondary'
    else:
        raise ValueError('这个引擎不在本组双 ASR 校验中')
    changed = 0
    for u in consensus.get('units') or []:
        if not u.get('needs_review'):
            continue
        u['final_text'] = str(u.get(field) or '').strip()
        u['final_source'] = source
        u['reviewed'] = True
        u['needs_review'] = False
        u['bulk_applied'] = engine
        changed += 1
    rebuild_stats(consensus)
    consensus.setdefault('stats', {})['bulk_applied_engine'] = engine
    return changed


def srt_cues_from_consensus(consensus: dict[str, Any]) -> list[dict[str, Any]]:
    cues = []
    for u in consensus.get('units', []):
        txt = str(u.get('final_text') or '').strip()
        if not txt:
            continue
        cues.append({'start': float(u.get('start', 0)), 'end': float(u.get('end', 0)), 'text': txt})
    cues.sort(key=lambda c: (c['start'], c['end']))
    return cues


def write_consensus_files(group_dir: str | Path, consensus: dict[str, Any]) -> None:
    gd = Path(group_dir)
    gd.mkdir(parents=True, exist_ok=True)
    (gd / 'consensus.json').write_text(json.dumps(consensus, ensure_ascii=False, indent=2), encoding='utf-8')
    (gd / 'conflicts.json').write_text(json.dumps({
        'stats': consensus.get('stats', {}),
        'conflicts': public_conflicts(consensus),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    (gd / 'original.srt').write_text(make_srt(srt_cues_from_consensus(consensus)), encoding='utf-8')