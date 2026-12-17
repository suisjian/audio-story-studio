#!/usr/bin/env python
"""Launch the local Audio Story Studio web UI."""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _free_port(start: int = 8787, tries: int = 30) -> int:
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', p))
                return p
            except OSError:
                continue
    return start


def main() -> None:
    ap = argparse.ArgumentParser(description='Audio Story Studio (local web UI)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=0, help='0 = auto pick from 8787')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    port = a.port or _free_port(8787)
    url = f'http://{a.host}:{port}'
    print('=' * 56)
    print('  读取、翻译、总结 · Audio Story Studio')
    print(f'  地址: {url}')
    print('  按 Ctrl+C 停止')
    print('=' * 56)
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    import uvicorn
    uvicorn.run('app.main:app', host=a.host, port=port, log_level='info')


if __name__ == '__main__':
    main()
