from __future__ import annotations

import re
from typing import Any, Iterable


TIME_RE = re.compile(r'(?P<h>\d{1,3}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{1,3})')


def fmt_ts(seconds: float) -> str:
    ms = int(round(max(0.0, float(seconds)) * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def fmt_clock(seconds: float) -> str:
    sec = int(round(max(0.0, float(seconds))))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f'{h}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


def parse_ts(s: str) -> float:
    m = TIME_RE.search(s)
    if not m:
        raise ValueError(f'bad timestamp: {s!r}')
    h, mi, sec = int(m['h']), int(m['m']), int(m['s'])
    ms = int((m['ms'] + '000')[:3])
    return h * 3600 + mi * 60 + sec + ms / 1000.0


def clean_text(text: str) -> str:
    text = (text or '').replace('\r', ' ').replace('\n', ' ').strip()
    return re.sub(r'[ \t]+', ' ', text)


def make_srt(cues: Iterable[dict[str, Any]]) -> str:
    out: list[str] = []
    idx = 0
    items = sorted(list(cues), key=lambda c: (float(c.get('start', 0)), float(c.get('end', 0))))
    for c in items:
        text = clean_text(str(c.get('text') or ''))
        if not text:
            continue
        idx += 1
        start = max(0.0, float(c.get('start', 0) or 0))
        end = max(start + 0.05, float(c.get('end', 0) or start + 0.05))
        out.append(str(idx))
        out.append(f'{fmt_ts(start)} --> {fmt_ts(end)}')
        out.append(text)
        out.append('')
    return '\n'.join(out)


def parse_srt(text: str) -> list[dict[str, Any]]:
    text = (text or '').replace('\r\n', '\n').replace('\r', '\n').lstrip('\ufeff')
    blocks = re.split(r'\n\s*\n', text.strip())
    cues: list[dict[str, Any]] = []
    for block in blocks:
        lines = [l.strip('\ufeff') for l in block.split('\n') if l.strip()]
        if not lines:
            continue
        i = 0
        if re.fullmatch(r'\d+', lines[0].strip()):
            i = 1
        if i >= len(lines) or '-->' not in lines[i]:
            continue
        a, b = lines[i].split('-->', 1)
        try:
            start = parse_ts(a.strip())
            end = parse_ts(b.strip().split(' ')[0])
        except Exception:
            continue
        payload = ' '.join(lines[i + 1:]).strip()
        cues.append({'start': start, 'end': end, 'text': payload})
    return cues


def srt_to_dicts(srt_text: str) -> list[dict[str, Any]]:
    return parse_srt(srt_text)


def compact_subtitle_text(cues: list[dict[str, Any]]) -> str:
    return '\n'.join(c.get('text', '') for c in cues if c.get('text'))