from __future__ import annotations

"""Watch a folder and auto-ingest new audio files as batches.

A daemon thread polls the configured watch directory.  A file is only ingested
once its size+mtime have been unchanged for watch_stable_seconds (so files
still being copied are not picked up half-written), and never twice (tracked in
data/watch_state.json).  New stable files found in one poll become one batch.
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from . import config, dedupe

_lock = threading.Lock()
_thread: threading.Thread | None = None
_stop: threading.Event | None = None
_candidates: dict[str, tuple[int, float, float]] = {}  # key -> (size, mtime, first_seen)
_ingested: set[str] = set()
_state: dict[str, Any] = {'running': False, 'last_scan': None, 'last_ingest': None,
                          'ingested': 0, 'pending': 0, 'error': None, 'dir': ''}


def _state_file() -> Path:
    return config.DATA_DIR / 'watch_state.json'


def _load_ingested() -> None:
    global _ingested
    try:
        p = _state_file()
        if p.is_file():
            data = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                _ingested = set(str(k) for k in data.get('ingested') or [])
    except Exception:
        _ingested = set()


def _save_ingested() -> None:
    try:
        config.ensure_dirs()
        tmp = _state_file().with_suffix('.json.tmp')
        tmp.write_text(json.dumps({'ingested': sorted(_ingested)}, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, _state_file())
    except Exception:
        pass


def _key(p: Path) -> str:
    try:
        return str(p.resolve()).casefold()
    except Exception:
        return str(p).casefold()


def scan_once(s: dict[str, Any], now: float | None = None) -> list[str]:
    """Return paths of new, stable, not-yet-ingested audio files under watch_dir."""
    now = time.time() if now is None else now
    wd = Path(str(s.get('watch_dir') or '')).expanduser()
    try:
        wd = wd.resolve()
    except Exception:
        return []
    if not wd.is_dir():
        return []
    # Never ingest our own runtime/upload tree.
    try:
        data_root = config.DATA_DIR.resolve()
        if wd == data_root or data_root in wd.parents:
            return []
    except Exception:
        pass
    _sv = s.get('watch_stable_seconds')
    stable = max(0.0, float(5 if _sv is None else _sv))
    try:
        files = dedupe.scan_audio_files(wd)
    except Exception:
        return []
    if not s.get('watch_recursive', True):
        files = [f for f in files if '/' not in str(f.get('rel') or '')]
    ready: list[str] = []
    for f in files:
        p = Path(str(f['path']))
        k = _key(p)
        if k in _ingested:
            _candidates.pop(k, None)
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        size, mtime = st.st_size, st.st_mtime
        cand = _candidates.get(k)
        if cand and cand[0] == size and cand[1] == mtime:
            first_seen = cand[2]
        else:
            first_seen = now
            _candidates[k] = (size, mtime, now)
        if now - first_seen >= stable:
            ready.append(str(p))
            _candidates.pop(k, None)
    _state['pending'] = len(_candidates)
    _state['last_scan'] = now
    _state['dir'] = str(wd)
    return ready


def ingest(paths: list[str], s: dict[str, Any]) -> str | None:
    """Create one batch for the given new files and queue scan(+process)."""
    if not paths:
        return None
    from .store import store
    from . import pipeline
    try:
        base = Path(os.path.commonpath([str(Path(p).parent) for p in paths]))
    except Exception:
        base = Path(paths[0]).parent
    name = f'监控 {len(paths)} 个音频'
    b = store.new_batch(name, str(base), kind='files')
    b['file_paths'] = list(paths)
    b['status'] = 'queued_scan'
    store.save(b)
    for p in paths:
        _ingested.add(_key(Path(p)))
    _save_ingested()
    _state['ingested'] = len(_ingested)
    _state['last_ingest'] = time.time()
    pipeline.submit_scan(b['id'], auto_process=bool(s.get('watch_auto_process', True)))
    return b['id']


def _loop(stop: threading.Event) -> None:
    _state['running'] = True
    _state['error'] = None
    _load_ingested()
    _state['ingested'] = len(_ingested)
    try:
        while not stop.is_set():
            s = config.load_settings()
            if not s.get('watch_enabled'):
                break
            try:
                ready = scan_once(s)
                if ready:
                    ingest(ready, s)
            except Exception as e:
                _state['error'] = str(e)
            _iv = s.get('watch_interval_seconds')
            interval = max(2.0, float(10 if _iv is None else _iv))
            stop.wait(interval)
    finally:
        _state['running'] = False


def apply(s: dict[str, Any]) -> None:
    """Start/stop the watcher to match settings (dir/interval read live each poll)."""
    global _thread, _stop
    with _lock:
        enabled = bool(s.get('watch_enabled'))
        wd = str(s.get('watch_dir') or '').strip()
        if enabled and wd:
            if _thread is None or not _thread.is_alive():
                _stop = threading.Event()
                _thread = threading.Thread(target=_loop, args=(_stop,), name='watch-folder', daemon=True)
                _thread.start()
        else:
            if _stop is not None:
                _stop.set()
            _thread = None
            _stop = None
            _state['running'] = False


def status() -> dict[str, Any]:
    with _lock:
        return dict(_state)
