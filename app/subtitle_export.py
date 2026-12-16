from __future__ import annotations

"""Copy finished subtitles next to each source audio file.

Files are written next to the audio (same folder), using the audio stem and
suffixes that cannot clash with common hand-written subtitle files:

    <stem>.original.srt   consensus source-language subtitle
    <stem>.zh.srt         final Chinese translation
    <stem>.bilingual.srt  original + Chinese
"""

from datetime import datetime
from pathlib import Path
from typing import Any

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


def export_group_subtitles(group_dir: str | Path, batch: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
    """Copy existing finished subtitles to each member audio's folder and record paths."""
    gd = Path(group_dir)
    available: list[tuple[str, Path]] = []
    for name, suffix in _SPECS:
        src = gd / name
        try:
            if src.is_file() and src.stat().st_size > 0:
                available.append((suffix, src))
        except OSError:
            continue
    rec: dict[str, Any] = {'files': [], 'folders': [], 'at': datetime.now().astimezone().isoformat(timespec='seconds')}
    if not available:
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
    rec['files'] = files
    rec['folders'] = folders
    if errors:
        rec['errors'] = errors[:20]
    group['exported_subtitles'] = rec
    return rec
