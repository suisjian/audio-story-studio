from __future__ import annotations

"""Content-based audio de-duplication.

Adapted from the user's own autotool/batchtool approach:
  - exact file SHA-256
  - nearby duration pre-filter
  - three 10ms-RMS-envelope/PCM cross-correlation probes (15%, 50%, 85% of the file)
Rewritten for this project with numpy and a cleaner result structure.
"""

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

import numpy as np

AUDIO_EXT = {'.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.wma',
             '.aiff', '.aif', '.ape', '.wv', '.mp4', '.mkv', '.m4v', '.webm'}
SKIP_DIR_NAMES = {'.git', '.venv', '__pycache__', 'node_modules', '.idea', '.vscode'}

CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


def _run(args: list[str], timeout: int | None = 120) -> subprocess.CompletedProcess:
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, creationflags=CREATE_NO_WINDOW)


def scan_audio_files(root: str | Path, extra_skip: list[Path] | None = None) -> list[dict[str, Any]]:
    root = Path(root).expanduser().resolve()
    extra_skip = [p.resolve() for p in (extra_skip or [])]
    files: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        keep = []
        for d in dirnames:
            if d in SKIP_DIR_NAMES or d.startswith('.'):
                continue
            cand = (dp / d).resolve()
            if any(cand == s or s in cand.parents for s in extra_skip):
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in AUDIO_EXT:
                continue
            p = dp / fn
            try:
                if p.stat().st_size < 1024:
                    continue
            except OSError:
                continue
            rel = str(p.relative_to(root)).replace('\\', '/')
            files.append({'path': str(p), 'rel': rel, 'size': p.stat().st_size, 'name': fn})
    files.sort(key=lambda f: f['rel'].lower())
    return files


def probe_audio(ffprobe: str, path: str) -> dict[str, Any] | None:
    if not ffprobe:
        return None
    try:
        cp = _run([ffprobe, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', path], timeout=90)
    except Exception:
        return None
    if cp.returncode != 0:
        return None
    try:
        import json
        data = json.loads(cp.stdout.decode('utf-8', 'replace'))
    except Exception:
        return None
    fmt = data.get('format') or {}
    streams = data.get('streams') or []
    audio_streams = [s for s in streams if s.get('codec_type') == 'audio']
    if not audio_streams:
        return None
    st = audio_streams[0]
    try:
        dur = float(fmt.get('duration') or st.get('duration') or 0)
    except Exception:
        dur = 0.0
    if dur <= 0.05:
        return None
    try:
        sr = int(st.get('sample_rate') or 0)
    except Exception:
        sr = 0
    try:
        ch = int(st.get('channels') or 0)
    except Exception:
        ch = 0
    try:
        br = int(fmt.get('bit_rate') or st.get('bit_rate') or 0)
    except Exception:
        br = 0
    return {
        'duration': round(dur, 3),
        'sample_rate': sr,
        'channels': ch,
        'codec': st.get('codec_name') or '',
        'bit_rate': br,
        'format': fmt.get('format_name') or '',
        'channel_layout': st.get('channel_layout') or '',
    }


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _segments_for(duration: float) -> list[tuple[float, float]]:
    if duration <= 20:
        return [(0.0, max(0.1, min(duration, 20.0)))]
    length = 15.0
    if duration < 60:
        length = max(5.0, duration / 4.0)
    out = []
    for pos in (0.15, 0.5, 0.85):
        start = duration * pos - length / 2.0
        start = max(0.0, min(start, max(0.0, duration - length)))
        out.append((round(start, 3), round(min(length, duration - start), 3)))
    return out


def _decode_8k(ffmpeg: str, path: str, start: float, length: float) -> bytes:
    cp = _run([ffmpeg, '-v', 'error', '-nostdin', '-ss', f'{start:.3f}', '-t', f'{length:.3f}',
               '-i', path, '-vn', '-ac', '1', '-ar', '8000', '-f', 's16le', '-'], timeout=120)
    return cp.stdout or b''


class Fingerprint:
    __slots__ = ('duration', 'segments')

    def __init__(self, duration: float, segments: list[dict[str, Any]]) -> None:
        self.duration = duration
        self.segments = segments


def fingerprint_item(ffmpeg: str, item: dict[str, Any]) -> Fingerprint:
    segs = []
    for start, length in _segments_for(float(item['duration'])):
        raw = _decode_8k(ffmpeg, item['path'], start, length)
        arr = np.frombuffer(raw[: len(raw) // 2 * 2], dtype='<i2').astype(np.float32)
        if arr.size < 160:
            env = np.zeros(4, dtype=np.float32)
            pcm = np.zeros(8, dtype=np.float32)
        else:
            frames = arr[: (arr.size // 80) * 80].reshape(-1, 80)
            env = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
            pcm = arr
        segs.append({'start': start, 'length': length, 'env': env, 'pcm': pcm})
    return Fingerprint(float(item['duration']), segs)


def _best_env_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 20) -> tuple[float, int]:
    n = min(len(a), len(b))
    if n < 8:
        return 0.0, 0
    best = -2.0
    best_lag = 0
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a64[: n - lag], b64[lag:n]
        else:
            x, y = a64[-lag:n], b64[: n + lag]
        m = min(len(x), len(y), 6000)
        if m < 8:
            continue
        x, y = x[:m], y[:m]
        den = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
        if den <= 0:
            continue
        c = float(np.dot(x, y) / den)
        if c > best:
            best, best_lag = c, lag
    return best, best_lag


def _pcm_corr(a: np.ndarray, b: np.ndarray, lag_ms: int, step: int = 16) -> float:
    # 8 kHz -> 8 samples per millisecond
    lag = lag_ms * 8
    if lag >= 0:
        x, y = a[: max(0, len(a) - lag)], b[lag:]
    else:
        x, y = a[-lag:], b[: max(0, len(b) + lag)]
    n = min(len(x), len(y))
    if n < 16:
        return 0.0
    x = x[: (n // step) * step:step].astype(np.float64)
    y = y[: (n // step) * step:step].astype(np.float64)
    den = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    if den <= 0:
        return 0.0
    return abs(float(np.dot(x, y) / den))


def fingerprint_similarity(a: Fingerprint, b: Fingerprint) -> tuple[float, float]:
    n = min(len(a.segments), len(b.segments))
    if n == 0:
        return 0.0, 0.0
    envs: list[float] = []
    pcs: list[float] = []
    for i in range(n):
        ea, eb = a.segments[i]['env'], b.segments[i]['env']
        ec, lag_frames = _best_env_corr(ea, eb, 20)
        envs.append(ec)
        if ec < 0.55:
            pcs.append(-1.0)
            continue
        center = lag_frames * 10
        best = -2.0
        best_lag = center
        pa, pb = a.segments[i]['pcm'], b.segments[i]['pcm']
        for lag_ms in range(center - 25, center + 26):
            c = _pcm_corr(pa, pb, lag_ms, step=16)
            if c > best:
                best, best_lag = c, lag_ms
        for lag_ms in (best_lag - 1, best_lag, best_lag + 1):
            c = _pcm_corr(pa, pb, lag_ms, step=1)
            if c > best:
                best = c
        pcs.append(best)
    return (min(pcs) if pcs else 0.0, min(envs) if envs else 0.0)


def quality_key(item: dict[str, Any]) -> tuple:
    codec = (item.get('codec') or '').lower()
    lossless = 1 if codec.startswith('pcm') or codec in ('flac', 'alac', 'wavpack', 'ape') else 0
    return (lossless, int(item.get('sample_rate') or 0), int(item.get('bit_rate') or 0),
            int(item.get('size') or 0))


def build_groups(items: list[dict[str, Any]], ffmpeg: str,
                 progress: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Return groups; each group: {representative, members, links}."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1) exact bytes (SHA-256)
    by_hash: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        h = it.get('sha256')
        if h:
            by_hash.setdefault(h, []).append(i)
    for idxs in by_hash.values():
        for k in range(1, len(idxs)):
            union(idxs[0], idxs[k])
    if progress:
        progress(f'完全相同的文件：{sum(1 for v in by_hash.values() if len(v) > 1)} 组')

    # 2) near duplicates: duration window then fingerprint
    order = sorted(range(n), key=lambda i: float(items[i]['duration']))
    fps: dict[int, Fingerprint] = {}
    pair_best: dict[tuple[int, int], float] = {}
    checked = 0
    for ai in range(n):
        ia = order[ai]
        da = float(items[ia]['duration'])
        for bi in range(ai + 1, n):
            ib = order[bi]
            db = float(items[ib]['duration'])
            if db - da > max(1.5, da * 0.004):
                break
            if find(ia) == find(ib):
                continue
            checked += 1
            if ia not in fps:
                fps[ia] = fingerprint_item(ffmpeg, items[ia])
            if ib not in fps:
                fps[ib] = fingerprint_item(ffmpeg, items[ib])
            pcm_min, env_min = fingerprint_similarity(fps[ia], fps[ib])
            pair_best[(ia, ib)] = pcm_min
            if pcm_min >= 0.90:
                union(ia, ib)
                if progress:
                    progress(f'检测到同内容：{items[ia]["rel"]}  <->  {items[ib]["rel"]}  ({pcm_min:.3f})')
    if progress:
        progress(f'内容比对 {checked} 对')

    groups_map: dict[int, list[int]] = {}
    for i in range(n):
        groups_map.setdefault(find(i), []).append(i)

    groups: list[dict[str, Any]] = []
    for idxs in groups_map.values():
        members = [items[i] for i in idxs]
        rep = max(members, key=quality_key)
        rep_idx = idxs[members.index(rep)]
        links: list[dict[str, Any]] = []
        for pos, i in enumerate(idxs):
            if i == rep_idx:
                continue
            sim = None
            for (a, b), v in pair_best.items():
                if {a, b} == {i, rep_idx}:
                    sim = round(v, 3)
                    break
            if sim is None:
                # Linked through union-find chain: find best direct pair inside group
                for (a, b), v in pair_best.items():
                    if a in idxs and b in idxs and {a, b}.__contains__(i):
                        sim = max(sim or 0.0, round(v, 3))
            # 'member' is the index WITHIN this group's members list (members is
            # built in idxs order), not the global items index.
            if items[i].get('sha256') == rep.get('sha256'):
                links.append({'member': pos, 'similarity': 1.0, 'kind': 'exact'})
            else:
                links.append({'member': pos, 'similarity': sim, 'kind': 'fingerprint'})
        groups.append({'representative': rep, 'members': members, 'links': links})
    groups.sort(key=lambda g: g['representative']['rel'].lower())
    return groups


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}'