import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from . import config

_lock = threading.Lock()
_cache: dict[str, str] | None = None


def _file() -> Path:
    return config.DATA_DIR / 'translation_cache.json'


def _load() -> dict[str, str]:
    global _cache
    if _cache is None:
        try:
            p = _file()
            data = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}
            _cache = data if isinstance(data, dict) else {}
        except Exception:
            _cache = {}
    return _cache


def make_key(provider: str, model: str, source: str, glossary: str = '') -> str:
    h = hashlib.sha256()
    for part in (provider or '', model or '', glossary or ''):
        h.update(part.encode('utf-8')); h.update(b'\x00')
    h.update((source or '').encode('utf-8'))
    return h.hexdigest()


def get_many(keys: list[str]) -> dict[str, str]:
    with _lock:
        c = _load()
        return {k: c[k] for k in keys if k in c and c[k]}


# Cap the cache so years of use cannot grow it without bound.  Eviction is
# FIFO by insertion order (oldest sentences go first); 20k sentences is far
# more than any realistic re-run working set.
MAX_ENTRIES = 20000


def put_many(items: dict[str, str]) -> None:
    if not items:
        return
    with _lock:
        c = _load()
        c.update(items)
        if len(c) > MAX_ENTRIES:
            for k in list(c.keys())[:len(c) - MAX_ENTRIES]:
                c.pop(k, None)
        try:
            config.ensure_dirs()
            tmp = _file().with_suffix('.json.tmp')
            tmp.write_text(json.dumps(c, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, _file())
        except Exception:
            pass


def clear() -> None:
    global _cache
    with _lock:
        _cache = {}
        try:
            _file().unlink(missing_ok=True)
        except Exception:
            pass


def size() -> int:
    with _lock:
        return len(_load())
