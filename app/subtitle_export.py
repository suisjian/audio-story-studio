from __future__ import annotations

"""Copy finished subtitles next to each source audio file.

Files are written next to the audio (same folder), using the audio stem and
suffixes that cannot clash with common hand-written subtitle files:

    <stem>.original.srt   consensus source-language subtitle
    <stem>.zh.srt         final Chinese translation
    <stem>.bilingual.srt  original + Chinese
    <stem>.ASR1.srt       raw subtitle from ASR1 (main / primary ASR)
    <stem>.ASR2.srt       raw subtitle from ASR2 (verification / secondary ASR)
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .consensus import units_for_engine
from .subtitles import make_srt

_SPECS = (
    ('original.srt', '.original.srt'),
    ('translated.srt', '.zh.srt'),
    ('bilingual.srt', '.bilingual.srt'),
)


def _audio_paths(batch: dict[str, Any], group: dict[str, Any]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p).lower()
        if key in seen:
            return
        try:
            if p.is_file():
                seen.add(key)
                out.append(p)
        except OSError:
            pass

    base = Path(str(batch.get('source') or ''))
    if str(base):
        for m in group.get('members') or []:
            rel = str(m.get('rel') or '')
            if rel:
                add(base / rel)
    for x in batch.get('file_paths') or []:
        if x:
            add(Path(str(x)))
    rep = group.get('representative') or {}
    if rep.get('path'):
        add(Path(str(rep['path'])))
    return out


def _asr_engine_order(gd: Path, group: dict[str, Any]) -> list[str]:
    """ASR engines in execution order: index 0 = ASR1 (main), index 1 = ASR2 (verification)."""
    order: list[str] = []

    def add(e: Any) -> None:
        e = str(e or '').strip()
        if e and e not in order:
            order.append(e)

    c: dict[str, Any] | None = None
    cp = gd / 'consensus.json'
    if cp.is_file():
        try:
            loaded = json.loads(cp.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                c = loaded
        except Exception:
            c = None
    # 1) The pipeline records available_engines in [primary, secondary] order.
    if isinstance(c, dict):
        for e in c.get('available_engines') or []:
            add(e)
    # 2) asr_meta/stage keys are inserted in the order the engines ran.
    for e in (group.get('asr_meta') or {}).keys():
        add(e)
    for k in (group.get('stages') or {}).keys():
        k = str(k)
        if k.startswith('asr:'):
            add(k[4:])
    # 3) Fall back to consensus roles, then any asr_*.json files on disk.
    if isinstance(c, dict):
        for e in (c.get('primary_engine'), c.get('secondary_engine')):
            add(e)
    if not order:
        for p in sorted(gd.glob('asr_*.json')):
            name = p.name
            if name.startswith('asr_') and name.endswith('.json'):
                add(name[4:-5])
    return order


def _asr_subtitle_specs(gd: Path, group: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return [(slot, engine, srt_text), ...] for the raw ASR1 / ASR2 results."""
    duration = float((group.get('representative') or {}).get('duration') or 0.0)
    specs: list[tuple[str, str, str]] = []
    for idx, engine in enumerate(_asr_engine_order(gd, group)):
        if idx >= 2:
            break
        slot = f'ASR{idx + 1}'
        p = gd / f'asr_{engine}.json'
        if not p.is_file():
            continue
        try:
            payload = json.loads(p.read_text(encoding='utf-8'))
            units = units_for_engine(payload, engine, duration)
            text = make_srt(units)
        except Exception:
            continue
        if text.strip():
            specs.append((slot, engine, text))
    return specs


def export_group_subtitles(group_dir: str | Path, batch: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
    """Copy finished subtitles + raw ASR1/ASR2 subtitles next to each member audio."""
    gd = Path(group_dir)
    available: list[tuple[str, Path]] = []
    for name, suffix in _SPECS:
        src = gd / name
        try:
            if src.is_file() and src.stat().st_size > 0:
                available.append((suffix, src))
        except OSError:
            continue
    asr_specs = _asr_subtitle_specs(gd, group)
    rec: dict[str, Any] = {'files': [], 'folders': [], 'at': datetime.now().astimezone().isoformat(timespec='seconds')}
    if asr_specs:
        rec['asr_slots'] = [{'slot': slot, 'engine': engine} for slot, engine, _ in asr_specs]
    if not available and not asr_specs:
        group['exported_subtitles'] = rec
        return rec
    errors: list[str] = []
    files: list[str] = []
    folders: list[str] = []
    for audio in _audio_paths(batch, group):
        folder = audio.parent
        for suffix, src in available:
            dst = folder / (audio.stem + suffix)
            try:
                dst.write_bytes(src.read_bytes())
                files.append(str(dst))
                f = str(folder)
                if f not in folders:
                    folders.append(f)
            except Exception as e:
                errors.append(f'{dst}: {e}')
        for slot, _engine, srt_text in asr_specs:
            dst = folder / f'{audio.stem}.{slot}.srt'
            try:
                dst.write_text(srt_text, encoding='utf-8')
                files.append(str(dst))
                f = str(folder)
                if f not in folders:
                    folders.append(f)
            except Exception as e:
                errors.append(f'{dst}: {e}')
    rec['files'] = files
    rec['folders'] = folders
    if errors:
        rec['errors'] = errors[:20]
    group['exported_subtitles'] = rec
    return rec
