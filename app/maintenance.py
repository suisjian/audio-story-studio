from __future__ import annotations

"""Storage maintenance: remove regenerable runtime artifacts so daily use does
not grow the data folder without bound.

What gets cleaned (all regenerable, never user results):
* prepared.wav of FINISHED groups (16 kHz mono working copy, ~1.8 MB/min;
  regenerated automatically if the group is re-processed);
* stale *.parts.json ASR chunk checkpoints (only useful mid-run);
* oversized run.log files (tail kept);
* orphaned data/uploads/<batch> folders whose batch no longer exists;
* leftover *.tmp files from interrupted atomic writes.

Never touched: subtitle/translation/story outputs, consensus, ASR result JSON,
the translation cache (capped separately) and the VRAM calibration file.
"""

from pathlib import Path
from typing import Any

from . import config, pipeline
from .store import store


def _rm(p: Path, stats: dict[str, int]) -> None:
    try:
        if p.is_file():
            size = p.stat().st_size
            p.unlink(missing_ok=True)
            stats['files'] += 1
            stats['bytes'] += size
    except Exception:
        pass


def sweep() -> dict[str, Any]:
    """Clean regenerable artifacts.  Skips batches that are currently running."""
    stats = {'files': 0, 'bytes': 0}
    known: set[str] = set()
    try:
        batches = store.list()
    except Exception:
        batches = []
    for b in batches:
        bid = str(b.get('id') or '')
        if not bid:
            continue
        known.add(bid)
        if pipeline.is_running(bid):
            continue
        bd = store.batch_dir(bid)
        for g in b.get('groups') or []:
            gd = store.group_dir(bid, str(g.get('id') or ''))
            if g.get('status') == 'done':
                _rm(gd / 'prepared.wav', stats)
            # Checkpoints are only meaningful while an ASR job is unfinished.
            for parts in gd.glob('asr_*.json.parts.json'):
                engine_result = gd / parts.name[:-len('.parts.json')]
                try:
                    finished = engine_result.is_file() and engine_result.stat().st_size > 10
                except OSError:
                    finished = False
                if finished or g.get('status') == 'done':
                    _rm(parts, stats)
        # Rotate an oversized log even if nothing new is being written.
        log = bd / 'run.log'
        try:
            if log.is_file() and log.stat().st_size > store.LOG_MAX_BYTES:
                data = log.read_bytes()[-store.LOG_KEEP_BYTES:]
                cut = data.find(b'\n')
                if cut >= 0:
                    data = data[cut + 1:]
                log.write_bytes(b'[log rotated]\n' + data)
        except Exception:
            pass
        for tmp in bd.rglob('*.tmp'):
            _rm(tmp, stats)
    # Orphaned upload folders (batch deleted outside store.delete, or crash).
    try:
        for up in config.UPLOADS_DIR.iterdir():
            if up.is_dir() and up.name not in known:
                for f in up.rglob('*'):
                    _rm(f, stats)
                try:
                    for d in sorted((p for p in up.rglob('*') if p.is_dir()), reverse=True):
                        d.rmdir()
                    up.rmdir()
                except Exception:
                    pass
    except Exception:
        pass
    for tmp in config.DATA_DIR.glob('*.tmp'):
        _rm(tmp, stats)
    return {'files': stats['files'], 'freed_bytes': stats['bytes'],
            'freed_mb': round(stats['bytes'] / (1024 * 1024), 1)}
