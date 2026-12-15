from __future__ import annotations

"""Audio inspection: stereo channel analysis and ASR input preparation.

This is a lightweight, explainable heuristic.  It never silently throws away
a vocal channel: when channels differ substantially it mixes them by default and
surfaces a warning in the UI.  The user can see exactly what was done in prep.json.
"""

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


def _run(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, creationflags=CREATE_NO_WINDOW)


def _windows(duration: float) -> list[tuple[float, float]]:
    if duration <= 30:
        return [(0.0, max(0.2, duration))]
    length = 20.0
    out = []
    for p in (0.1, 0.5, 0.9):
        st = max(0.0, min(duration - length, duration * p - length / 2))
        out.append((round(st, 3), length))
    return out


def analyze_channels(ffmpeg: str, path: str, duration: float, channels: int) -> dict[str, Any]:
    result: dict[str, Any] = {'channels': int(channels or 0), 'duration': duration}
    if not channels or channels == 1:
        result.update({'kind': 'mono', 'suggestion': 'mix',
                       'advice': '单声道音频，直接识别。', 'stats': {}})
        return result
    if channels != 2:
        result.update({'kind': 'multichannel', 'suggestion': 'mix',
                       'advice': f'{channels} 声道音频；当前会自动混为单声道。若是多人各自独立声道，请谨慎。',
                       'stats': {}})
        return result

    rs: list[tuple[float, float, float]] = []
    window_rows = []
    for st, ln in _windows(duration):
        cp = _run([ffmpeg, '-v', 'error', '-nostdin', '-ss', f'{st:.3f}', '-t', f'{ln:.3f}',
                   '-i', path, '-vn', '-ac', '2', '-ar', '16000', '-f', 's16le', '-'], timeout=120)
        raw = cp.stdout or b''
        if len(raw) < 8:
            continue
        a = np.frombuffer(raw[: len(raw) // 4 * 4], dtype='<i2').astype(np.float64).reshape(-1, 2)
        if a.shape[0] < 100:
            continue
        l, r = a[:, 0], a[:, 1]
        rms_l = float(np.sqrt(np.mean(l * l)) / 32768.0)
        rms_r = float(np.sqrt(np.mean(r * r)) / 32768.0)
        if np.std(l) > 0 and np.std(r) > 0:
            corr = float(np.corrcoef(l, r)[0, 1])
        else:
            corr = 0.0
        rs.append((rms_l, rms_r, corr))
        window_rows.append({'start': st, 'length': ln,
                            'rms_left': round(rms_l, 6), 'rms_right': round(rms_r, 6), 'corr': round(corr, 4)})

    if not rs:
        result.update({'kind': 'unknown', 'suggestion': 'mix',
                       'advice': '无法分析声道，按单声道混音识别。', 'stats': {}})
        return result

    rms_l = float(np.mean([x[0] for x in rs]))
    rms_r = float(np.mean([x[1] for x in rs]))
    corr = float(np.mean([x[2] for x in rs]))
    result['stats'] = {'rms_left': round(rms_l, 6), 'rms_right': round(rms_r, 6),
                       'corr': round(corr, 4), 'windows': window_rows}
    if max(rms_l, rms_r) < 0.0005:
        kind, sug, advice = 'silent', 'mix', '音频几乎无声。'
    elif rms_l < rms_r * 0.03:
        kind, sug, advice = 'only_right', 'right', '左声道几乎无声，只取右声道，避免把有效声音冲淡。'
    elif rms_r < rms_l * 0.03:
        kind, sug, advice = 'only_left', 'left', '右声道几乎无声，只取左声道，避免把有效声音冲淡。'
    elif corr >= 0.97:
        kind, sug, advice = 'same', 'left', '左右声道内容基本相同；取一条声道，避免混音带来的梳状滤波。'
    elif corr < 0.30:
        kind, sug, advice = 'different', 'mix',
        '左右声道差异很大：可能是双耳录音（同一内容的两路麦克风），也可能是左右分别有不同声音。当前仍按常规混为单声道；如怀疑左右是不同人声，请在审阅时留意漏字或串话。'
    else:
        kind, sug, advice = 'partial', 'mix', '左右声道部分相关，按常规混为单声道。'
    result.update({'kind': kind, 'suggestion': sug, 'advice': advice})
    return result


def prepare_wav(ffmpeg: str, source_path: str, out_path: str, duration: float,
                channels: int, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create the 16kHz mono PCM WAV used by every ASR backend."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suggestion = (analysis or {}).get('suggestion') or 'mix'
    cmd = [ffmpeg, '-y', '-v', 'error', '-nostdin', '-i', source_path, '-vn', '-map', '0:a:0']
    mode = 'mix'
    if suggestion in ('left', 'right') and int(channels or 0) >= 2:
        mode = suggestion
        c = 'c0' if suggestion == 'left' else 'c1'
        cmd += ['-af', f'pan=mono|c0={c}']
    cmd += ['-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(out)]
    cp = _run(cmd, timeout=1800)
    if cp.returncode != 0 or not out.exists() or out.stat().st_size < 100:
        raise RuntimeError('ffmpeg 准备音频失败: ' + cp.stderr.decode('utf-8', 'replace')[-800:])
    return {'path': str(out), 'mode': mode, 'sample_rate': 16000, 'channels': 1, 'duration': duration}