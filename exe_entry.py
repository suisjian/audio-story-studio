#!/usr/bin/env python
"""Frozen executable entrypoint for Audio Story Studio.

The source run.py remains the best way to develop.  This entrypoint is used by
PyInstaller: it points data/settings at the folder that contains the .exe and
imports the same FastAPI application.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path


def _base_dir() -> Path:
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _free_port(start: int = 8787, tries: int = 30) -> int:
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', p))
                return p
            except OSError:
                continue
    return start


def _app_already_running(port: int) -> bool:
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d/api/health' % port, timeout=1.5) as r:
            j = json.loads(r.read().decode('utf-8', 'replace'))
            return bool(j.get('ok'))
    except Exception:
        return False


def _setup_console() -> None:
    try:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass


def main() -> None:
    _setup_console()
    ap = argparse.ArgumentParser(description='Audio Story Studio (Windows executable)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=0, help='0 = auto pick from 8787')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()

    base = _base_dir()
    os.chdir(str(base))
    os.environ.setdefault('STORY_DATA_DIR', str(base / 'data'))
    if not getattr(sys, 'frozen', False):
        sys.path.insert(0, str(base))

    if not a.no_browser and a.port == 0 and _app_already_running(8787):
        print('Audio Story Studio 已经在运行: http://127.0.0.1:8787')
        webbrowser.open('http://127.0.0.1:8787')
        return

    port = a.port or _free_port(8787)
    url = 'http://%s:%d' % (a.host, port)
    print('=' * 58)
    print('  读取、翻译、总结 · Audio Story Studio')
    print('  地址: ' + url)
    print('  按 Ctrl+C 或关闭这个窗口即可停止')
    print('=' * 58)
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    from app.main import app
    import uvicorn
    uvicorn.run(app, host=a.host, port=port, log_level='info')


if __name__ == '__main__':
    main()
