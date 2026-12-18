from __future__ import annotations

import copy
import json
import os
import secrets
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from . import config


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


class Store:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.batches: dict[str, dict[str, Any]] = {}
        config.ensure_dirs()
        self.reload()

    def reload(self) -> None:
        with self.lock:
            self.batches.clear()
            for path in config.BATCHES_DIR.glob('*/batch.json'):
                try:
                    b = json.loads(path.read_text(encoding='utf-8'))
                    if isinstance(b, dict) and b.get('id'):
                        self.batches[b['id']] = b
                except Exception:
                    pass

    def new_batch(self, name: str, source: str, kind: str = 'path') -> dict[str, Any]:
        bid = time.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(2)
        with self.lock:
            batch = {
                'id': bid,
                'name': name,
                'source': str(source),
                'kind': kind,
                'created_at': now_iso(),
                'options': config.batch_options_from_settings(),
                'status': 'uploading' if kind == 'upload' else 'queued_scan',
                'progress': {'phase': 'init', 'done': 0, 'total': 0},
                'groups': [],
                'error': None,
                'stats': {'files': 0, 'unique': 0, 'done': 0, 'failed': 0, 'conflicts': 0},
            }
            self.batches[bid] = batch
            self.save(batch)
        return batch

    def batch_dir(self, bid: str) -> Path:
        return config.BATCHES_DIR / bid

    def group_dir(self, bid: str, gid: str) -> Path:
        return self.batch_dir(bid) / 'groups' / gid

    def save(self, batch: dict[str, Any]) -> None:
        with self.lock:
            atomic_write_json(self.batch_dir(batch['id']) / 'batch.json', batch)

    def get(self, bid: str) -> dict[str, Any] | None:
        with self.lock:
            return self.batches.get(bid)

    def snapshot(self, bid: str) -> dict[str, Any] | None:
        """Deep copy of a batch taken under the lock.  API handlers use this instead
        of get()+deepcopy so serialization never races a pipeline thread mutating the
        live batch object (get() intentionally returns the shared reference that the
        pipeline updates in place for real-time progress)."""
        with self.lock:
            b = self.batches.get(bid)
            return copy.deepcopy(b) if b is not None else None

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            items = list(self.batches.values())
        return sorted(items, key=lambda b: b.get('created_at', ''), reverse=True)

    def delete(self, bid: str) -> bool:
        with self.lock:
            if bid not in self.batches:
                return False
            self.batches.pop(bid, None)
        path = self.batch_dir(bid)
        if path.exists() and path.resolve().is_relative_to(config.BATCHES_DIR.resolve()):
            shutil.rmtree(path, ignore_errors=True)
        up = config.UPLOADS_DIR / bid
        if up.exists() and up.resolve().is_relative_to(config.UPLOADS_DIR.resolve()):
            shutil.rmtree(up, ignore_errors=True)
        return True

    # run.log is append-only during processing (tqdm lines can be frequent).
    # Rotate in place so a long-lived batch log cannot grow without bound.
    LOG_MAX_BYTES = 512 * 1024
    LOG_KEEP_BYTES = 256 * 1024

    def log(self, bid: str, message: str) -> None:
        try:
            d = self.batch_dir(bid)
            d.mkdir(parents=True, exist_ok=True)
            with self.lock:
                p = d / 'run.log'
                try:
                    if p.exists() and p.stat().st_size > self.LOG_MAX_BYTES:
                        data = p.read_bytes()[-self.LOG_KEEP_BYTES:]
                        cut = data.find(b'\n')
                        if cut >= 0:
                            data = data[cut + 1:]
                        p.write_bytes(b'[log rotated]\n' + data)
                except Exception:
                    pass
                with p.open('a', encoding='utf-8') as f:
                    f.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
        except Exception:
            pass

    def read_log(self, bid: str, tail: int = 200) -> str:
        p = self.batch_dir(bid) / 'run.log'
        if not p.exists():
            return ''
        try:
            lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
            return '\n'.join(lines[-tail:])
        except Exception:
            return ''

    def summary(self, batch: dict[str, Any]) -> dict[str, Any]:
        return batch


store = Store()