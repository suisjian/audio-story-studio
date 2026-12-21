from __future__ import annotations

"""Copy finished subtitles out to the user's audio folders.

Layout (per unique audio group):

* <audio stem>.zh.srt      final Chinese translation, written NEXT TO each
                           source audio file (the deliverable people use).
* <rep stem>.original.srt  final source-language subtitle, and
* <rep stem>.bilingual.srt original + Chinese,
  both written into a single archive sub-folder (字幕存档) created inside the
  folder that contains all the batch's audio files, so audio folders stay clean.

Raw per-engine ASR1 / ASR2 subtitles are intentionally NOT exported any more.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

# Final Chinese goes next to the audio; everything else goes to the archive folder.
_ZH_SPEC = ('translated.srt', '.zh.srt')
_ARCHIVE_SPECS = (
    ('original.srt', '.original.srt'),
    ('bilingual.srt', '.bilingual.srt'),
)
ARCHIVE_DIRNAME = '字幕存档'


def _norm_key(p: Path) -> str:
    try:
        return str(p.resolve()).lower()
    except Exception:
        return str(p).lower()


def _owned_audio_keys(batch: dict[str, Any], group: dict[str, Any]) -> set[str]:
    """Audio paths that really belong to THIS group (its members + representative).
    Used as a hard guard: an export may never write a zh.srt onto another group's
    audio, even if some future code path accidentally hands us batch-wide paths."""
    keys: set[str] = set()
    base = Path(str(batch.get('source') or ''))
    if str(base):
        for m in group.get('members') or []:
            rel = str(m.get('rel') or '')
            if rel:
                keys.add(_norm_key(base / rel))
    rep = group.get('representative') or {}
    if rep.get('path'):
        keys.add(_norm_key(Path(str(rep['path']))))
    return keys


def _audio_paths(batch: dict[str, Any], group: dict[str, Any]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        key = _norm_key(p)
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
    # NOTE: do NOT add batch['file_paths'] here — those are ALL files of the
    # batch, so a 'files' batch would write every group's zh.srt onto every
    # audio (the last exported group's translation overwrites all others).
    # Group members are resolved through source + rel above (rel may also be an
    # absolute path when the batch spans drives).
    rep = group.get('representative') or {}
    if rep.get('path'):
        add(Path(str(rep['path'])))
    return out


def _archive_root(batch: dict[str, Any], group_dir: Path) -> Path:
    """The folder that holds all the batch's audio; archive sub-folder lives here."""
    root = Path(str(batch.get('source') or ''))
    try:
        if root.is_dir():
            return root
    except OSError:
        pass
    return group_dir


def export_group_subtitles(group_dir: str | Path, batch: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
    """Write final Chinese next to each audio; archive original/bilingual centrally."""
    gd = Path(group_dir)
    rec: dict[str, Any] = {'files': [], 'folders': [], 'at': datetime.now().astimezone().isoformat(timespec='seconds')}
    errors: list[str] = []
    files: list[str] = []
    folders: list[str] = []

    def note(folder: Path) -> None:
        f = str(folder)
        if f not in folders:
            folders.append(f)

    # 1) Final Chinese next to every member audio.
    zh_name, zh_suffix = _ZH_SPEC
    zh_src = gd / zh_name
    zh_ok = False
    try:
        zh_ok = zh_src.is_file() and zh_src.stat().st_size > 0
    except OSError:
        zh_ok = False
    if zh_ok:
        owned = _owned_audio_keys(batch, group)
        for audio in _audio_paths(batch, group):
            if _norm_key(audio) not in owned:
                errors.append(f'{audio}: 不属于本组，已跳过（避免跨组覆盖 zh.srt）')
                continue
            dst = audio.parent / (audio.stem + zh_suffix)
            try:
                src_bytes = zh_src.read_bytes()
                dst.write_bytes(src_bytes)
                if dst.read_bytes() != src_bytes:
                    errors.append(f'{dst}: 写入后回读校验不一致')
                    continue
                files.append(str(dst))
                note(audio.parent)
            except Exception as e:
                errors.append(f'{dst}: {e}')

    # 2) Original + bilingual into one archive sub-folder under the audio root.
    rep = group.get('representative') or {}
    rep_path_str = str(rep.get('path') or rep.get('rel') or '')
    rep_stem = Path(rep_path_str).stem or str(group.get('id') or 'audio')
    archive_items: list[tuple[str, Path]] = []
    for name, _suffix in _ARCHIVE_SPECS:
        src = gd / name
        try:
            if src.is_file() and src.stat().st_size > 0:
                archive_items.append((name, src))
        except OSError:
            continue
    if archive_items:
        # Layout: <audio folder>/字幕存档/<audio name>/original.srt (+ bilingual.srt).
        # One per-audio subfolder under 字幕存档, so same-named audios in different
        # folders never collide, and multi-folder drops never land on a drive root.
        rep_dir = Path(rep_path_str).parent if rep_path_str else None
        base_dir = rep_dir if (rep_dir is not None and str(rep_dir) not in ('', '.', '\\')) else _archive_root(batch, gd)
        archive = base_dir / ARCHIVE_DIRNAME / rep_stem
        try:
            archive.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            errors.append(f'{archive}: {e}')
            archive = None
        if archive is not None:
            rec['archive'] = str(archive)
            for name, src in archive_items:
                dst = archive / name
                try:
                    dst.write_bytes(src.read_bytes())
                    files.append(str(dst))
                    note(archive)
                except Exception as e:
                    errors.append(f'{dst}: {e}')

    rec['files'] = files
    rec['folders'] = folders
    if errors:
        rec['errors'] = errors[:20]
    group['exported_subtitles'] = rec
    return rec
