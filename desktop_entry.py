#!/usr/bin/env python
"""Native desktop window for Audio Story Studio.

Uses pywebview (Edge WebView2 on Windows) to render the same UI in a normal
application window.  All API calls go through an in-process ASGI TestClient:
no browser, no listening socket and no localhost HTTP interface are used.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
FROZEN = bool(getattr(sys, 'frozen', False))
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else ROOT_DIR
if FROZEN:
    os.environ.setdefault('STORY_DATA_DIR', str(APP_DIR / 'data'))
if str(ROOT_DIR) not in sys.path and not FROZEN:
    sys.path.insert(0, str(ROOT_DIR))


def _load_main_app():
    from app.main import app
    return app


class DesktopApi:
    """Small JS-to-Python bridge; methods are exposed as window.pywebview.api.*."""

    def __init__(self) -> None:
        self._window: Any = None
        self._client: Any = None
        self._lock = threading.Lock()
        self._clip_cache: dict[str, dict[str, Any]] = {}

    def _get_client(self):
        if self._client is None:
            from fastapi.testclient import TestClient
            self._client = TestClient(_load_main_app(), raise_server_exceptions=False)
        return self._client

    def http_request(self, method: str, url: str, body: Any = None) -> dict[str, Any]:
        """Run the existing FastAPI routes in-process (ASGI transport, no socket)."""
        try:
            content = None
            headers = {}
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False)
            if isinstance(body, str) and body:
                content = body.encode('utf-8')
                headers['content-type'] = 'application/json; charset=utf-8'
            with self._lock:
                r = self._get_client().request(str(method).upper(), str(url), content=content, headers=headers)
            return {'status': r.status_code, 'contentType': r.headers.get('content-type', ''), 'text': r.text}
        except Exception as e:
            return {'status': 500, 'contentType': 'application/json',
                    'text': json.dumps({'detail': str(e)}, ensure_ascii=False)}

    def pick_folder(self) -> str | None:
        try:
            import webview
            res = self._window.create_file_dialog(webview.FOLDER_DIALOG)
            if not res:
                return None
            if isinstance(res, (list, tuple)):
                return str(res[0])
            return str(res)
        except Exception as e:
            print('pick_folder error:', repr(e), flush=True)
            return None

    def pick_files(self) -> list[str]:
        """Open native multi-select dialog for audio files (desktop only)."""
        try:
            import webview
            res = self._window.create_file_dialog(
                webview.OPEN_DIALOG, allow_multiple=True,
                file_types=('音频文件 (*.wav;*.mp3;*.flac;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.aiff;*.aif;*.ape;*.wv;*.mp4;*.mkv;*.m4v;*.webm)', '所有文件 (*.*)'))
            if not res:
                return []
            if isinstance(res, str):
                return [res]
            return [str(x) for x in res]
        except Exception as e:
            print('pick_files error:', repr(e), flush=True)
            return []

    def _choose_save_path(self, default_name: str):
        import webview
        res = self._window.create_file_dialog(webview.SAVE_DIALOG, save_filename=default_name)
        if not res:
            return None
        return str(res[0] if isinstance(res, (list, tuple)) else res)

    def save_output(self, bid: str, gid: str, name: str) -> dict[str, Any]:
        """Save a copy of an output file via the native Save dialog (desktop only)."""
        try:
            from app.store import store
            if not name or Path(name).name != name:
                return {'ok': False, 'error': '非法文件名'}
            src = store.group_dir(bid, gid) / name
            if not src.exists() or not src.is_file():
                return {'ok': False, 'error': '文件不存在'}
            dest = self._choose_save_path(name)
            if not dest:
                return {'ok': True, 'cancelled': True}
            Path(dest).write_bytes(src.read_bytes())
            return {'ok': True, 'path': dest}
        except Exception as e:
            return {'ok': False, 'error': str(e)}

    def save_asr_docx(self, bid: str, gid: str, engine: str) -> dict[str, Any]:
        """Build a Word transcript for an ASR result and save it via the Save dialog."""
        try:
            if not engine or Path(engine).name != engine or '..' in engine or len(engine) > 200:
                return {'ok': False, 'error': '不支持的识别引擎'}
            from app.store import store
            from app.word_export import build_asr_docx
            b = store.get(bid)
            g = next((x for x in (b or {}).get('groups', []) if x.get('id') == gid), None)
            if g is None:
                return {'ok': False, 'error': '音频组不存在'}
            p = store.group_dir(bid, gid) / f'asr_{engine}.json'
            if not p.exists():
                return {'ok': False, 'error': '还没有这个引擎的识别结果'}
            payload = json.loads(p.read_text(encoding='utf-8'))
            payload['_docx_source'] = str(g.get('title') or (g.get('representative') or {}).get('rel') or gid)
            data = build_asr_docx(payload, payload.get('_docx_source') or gid)
            dest = self._choose_save_path(f'{gid}_{engine}_asr.docx')
            if not dest:
                return {'ok': True, 'cancelled': True}
            Path(dest).write_bytes(data)
            return {'ok': True, 'path': dest}
        except Exception as e:
            return {'ok': False, 'error': str(e)}

    def conflict_audio_clip(self, bid: str, gid: str, unit_id: str) -> dict[str, Any]:
        """Cut a small 16 kHz mono wav for one conflict and return it as a data URL."""
        try:
            from app import config
            from app.store import store
            b = store.get(bid)
            if b is None:
                return {'ok': False, 'error': '批次不存在'}
            g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
            if g is None:
                return {'ok': False, 'error': '音频组不存在'}
            gd = store.group_dir(bid, gid)
            cp = gd / 'consensus.json'
            c = json.loads(cp.read_text(encoding='utf-8'))
            u = next((x for x in c.get('units', []) if x.get('id') == unit_id), None)
            if u is None:
                return {'ok': False, 'error': '冲突段不存在'}
            path = str(g.get('representative', {}).get('path') or '')
            duration = float(g.get('representative', {}).get('duration') or 0)
            ffmpeg = str(config.load_settings().get('ffmpeg_path') or '')
            # Prefer the corrected review window (Whisper-aligned, text-length aware).
            if u.get('review_start') is not None and u.get('review_end') is not None:
                start = max(0.0, float(u.get('review_start') or 0.0))
                end = float(u.get('review_end') or start)
            else:
                start = max(0.0, min(float(u.get('start', 0.0)), float(u.get('end', 0.0))) - 0.3)
                end = max(float(u.get('start', 0.0)), float(u.get('end', 0.0))) + 0.4
            if duration > 0:
                end = min(duration, end)
            if end <= start:
                end = start + max(1.5, (len(str(u.get('secondary_text') or '')) + 1) / 6.0)
            cap_applied = False
            if end - start > 300.0:
                end = start + 300.0
                cap_applied = True
            key = '%s|%s|%s|%.3f|%.3f' % (bid, gid, unit_id, start, end)
            if key in self._clip_cache:
                return self._clip_cache[key]
            # MP3 (64 kbps) keeps long review windows small enough for the JS bridge.
            cmd = [ffmpeg, '-v', 'error', '-nostdin', '-ss', '%.3f' % start, '-i', path,
                   '-t', '%.3f' % (end - start), '-vn', '-ac', '1', '-ar', '16000',
                   '-c:a', 'libmp3lame', '-b:a', '64k', '-f', 'mp3', '-']
            cp2 = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 timeout=180, creationflags=0x08000000 if os.name == 'nt' else 0)
            if cp2.returncode != 0 or len(cp2.stdout) < 100:
                return {'ok': False, 'error': (cp2.stderr or b'').decode('utf-8', 'replace')[-300:] or 'ffmpeg 截取失败'}
            data_url = 'data:audio/mpeg;base64,' + base64.b64encode(cp2.stdout).decode('ascii')
            out = {'ok': True, 'dataUrl': data_url, 'start': round(start, 3), 'end': round(end, 3),
                   'confidence': 'segment', 'clipped': cap_applied}
            self._clip_cache[key] = out
            return out
        except Exception as e:
            return {'ok': False, 'error': str(e)}

    def translation_compare_audio_clip(self, bid: str, gid: str, item_id: str) -> dict[str, Any]:
        """Cut a small 16 kHz mono mp3 for one translation-compare cue (audition)."""
        try:
            from app import config
            from app.store import store
            b = store.get(bid)
            if b is None:
                return {'ok': False, 'error': '批次不存在'}
            g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
            if g is None:
                return {'ok': False, 'error': '音频组不存在'}
            gd = store.group_dir(bid, gid)
            cp = gd / 'translation_compare.json'
            c = json.loads(cp.read_text(encoding='utf-8'))
            u = next((x for x in c.get('items', []) if str(x.get('id')) == str(item_id)), None)
            if u is None:
                return {'ok': False, 'error': '字幕条目不存在'}
            path = str(g.get('representative', {}).get('path') or '')
            duration = float(g.get('representative', {}).get('duration') or 0)
            ffmpeg = str(config.load_settings().get('ffmpeg_path') or '')
            start = max(0.0, float(u.get('start', 0.0) or 0.0) - 0.3)
            end = float(u.get('end', start) or start) + 0.5
            if duration > 0:
                end = min(duration, end)
            if end <= start:
                end = start + 1.5
            cap_applied = False
            if end - start > 300.0:
                end = start + 300.0
                cap_applied = True
            key = '%s|%s|tc|%s|%.3f|%.3f' % (bid, gid, item_id, start, end)
            if key in self._clip_cache:
                return self._clip_cache[key]
            cmd = [ffmpeg, '-v', 'error', '-nostdin', '-ss', '%.3f' % start, '-i', path,
                   '-t', '%.3f' % (end - start), '-vn', '-ac', '1', '-ar', '16000',
                   '-c:a', 'libmp3lame', '-b:a', '64k', '-f', 'mp3', '-']
            cp2 = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 timeout=180, creationflags=0x08000000 if os.name == 'nt' else 0)
            if cp2.returncode != 0 or len(cp2.stdout) < 100:
                return {'ok': False, 'error': (cp2.stderr or b'').decode('utf-8', 'replace')[-300:] or 'ffmpeg 截取失败'}
            data_url = 'data:audio/mpeg;base64,' + base64.b64encode(cp2.stdout).decode('ascii')
            out = {'ok': True, 'dataUrl': data_url, 'start': round(start, 3), 'end': round(end, 3),
                   'confidence': 'segment', 'clipped': cap_applied}
            self._clip_cache[key] = out
            return out
        except Exception as e:
            return {'ok': False, 'error': str(e)}

def build_desktop_html() -> str:
    """Inline index.html + style.css + app.js so the window needs no HTTP server."""
    base = Path(__file__).resolve().parent
    html = (base / 'app' / 'static' / 'index.html').read_text(encoding='utf-8')
    css = (base / 'app' / 'static' / 'style.css').read_text(encoding='utf-8')
    js = (base / 'app' / 'static' / 'app.js').read_text(encoding='utf-8')
    html = re.sub(r'<link[^>]+href="[^"]*style\.css[^"]*"[^>]*>', lambda m: '<style>\n' + css + '\n</style>', html, count=1)
    html = re.sub(r'<script[^>]+src="[^"]*app\.js[^"]*"\s*></script>',
                  lambda m: '<script>window.__DESKTOP__ = true;</script>\n<script>\n' + js + '\n</script>', html, count=1)
    return html


_SINGLE_MUTEX = None


def _try_single_instance() -> bool:
    """Return False when another desktop window (source run or exe) already exists."""
    global _SINGLE_MUTEX
    if os.name != 'nt':
        return True
    try:
        import ctypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        k32.CreateMutexW.restype = ctypes.c_void_p
        h = k32.CreateMutexW(None, False, 'Local\\AudioStoryStudioDesktop.single')
        _SINGLE_MUTEX = h
        if not h:
            return True
        return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS
    except Exception:
        return True


def _warn_already_running() -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None, '音频故事档案已经在运行中。请切换到已有的窗口。', 'Audio Story Studio', 0x40)
    except Exception:
        pass


def _drop_log(msg: Any) -> None:
    """Small append-only diagnostic log for drag/drop attempts (data/drop_debug.log)."""
    try:
        base = Path(os.environ.get('STORY_DATA_DIR') or (APP_DIR / 'data'))
        base.mkdir(parents=True, exist_ok=True)
        with (base / 'drop_debug.log').open('a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + str(msg)[:4000] + '\n')
    except Exception:
        pass


def _drop_print(*args: Any) -> None:
    """Console logging must never fail on a GBK console when paths contain Japanese/Chinese."""
    try:
        print(*args, flush=True)
    except Exception:
        try:
            print(' '.join(ascii(a) for a in args), flush=True)
        except Exception:
            pass


def _install_desktop_drop(window: Any) -> None:
    """Use pywebview's WebView2 DOM drop event to get real dropped file paths.

    Plain HTML5 drag-and-drop in WebView2 does not expose absolute paths; the
    DOM bridge adds pywebviewFullPath for dropped files.  Listen on <body> so a
    file dropped anywhere in the window is accepted, then call
    window.__desktopDropPaths(paths) in app.js to scan exactly those files (or
    expand dropped folders).
    """
    state = {'installed': False}

    def on_loaded() -> None:
        if state['installed']:
            return
        _drop_log('loaded event; installing body-wide drop listener')
        try:
            from webview.dom import DOMEventHandler
            el = window.dom.body
            if el is None:
                el = window.dom.get_element('#dropzone')
            if el is None:
                print('desktop drop: body/dropzone not found', flush=True)
                return

            def on_drop(event: Any) -> None:
                try:
                    files = ((event or {}).get('dataTransfer') or {}).get('files') or []
                    summary = [{'name': f.get('name'), 'size': f.get('size'),
                                'path': f.get('pywebviewFullPath')} for f in files if isinstance(f, dict)]
                    _drop_log('drop event files: ' + repr(summary)[:3000])
                    paths = [str(f.get('pywebviewFullPath')) for f in files
                             if isinstance(f, dict) and f.get('pywebviewFullPath')]
                    _drop_print('desktop drop paths:', ascii(paths))
                    if paths:
                        js = 'window.__desktopDropPaths && window.__desktopDropPaths(' + json.dumps(paths, ensure_ascii=False) + ')'
                        window.evaluate_js(js)
                    else:
                        window.evaluate_js('window.__desktopDropUnavailable && window.__desktopDropUnavailable()')
                except Exception as e:
                    _drop_log('drop handler error: ' + repr(e))
                    _drop_print('desktop drop handler error:', ascii(str(e)))

            el.events.drop += DOMEventHandler(on_drop, prevent_default=True)
            state['installed'] = True
            _drop_log('body-wide drop listener installed')
            print('desktop drop listener installed (body)', flush=True)
        except Exception as e:
            _drop_log('drop install error: ' + repr(e))
            _drop_print('desktop drop install error:', ascii(str(e)))

    window.events.loaded += on_loaded


def main() -> None:
    ap = argparse.ArgumentParser(description='Audio Story Studio desktop window (no browser, no localhost API)')
    ap.add_argument('--smoke-test', action='store_true', help='evaluate a JS probe and close automatically')
    args = ap.parse_args()

    if not args.smoke_test and not _try_single_instance():
        _warn_already_running()
        return

    os.chdir(str(APP_DIR))
    import webview

    api = DesktopApi()
    window = webview.create_window(
        '读取、翻译、总结 · Audio Story Studio',
        html=build_desktop_html(),
        js_api=api,
        width=1440,
        height=960,
        min_size=(1000, 640),
        confirm_close=False,
        text_select=True,
    )
    api._window = window
    _install_desktop_drop(window)

    if args.smoke_test:
        def probe():
            time.sleep(3.0)
            try:
                title = window.evaluate_js('document.querySelector("#batchTitle") ? document.querySelector("#batchTitle").textContent : ""')
                has_bridge = window.evaluate_js('!!(window.pywebview && window.pywebview.api)')
                test = window.evaluate_js('window.pywebview.api.http_request("GET", "/api/health", null).then(function(r){ window.__smokeHealth = r.status + ":" + (JSON.parse(r.text).version || ""); }); 1')
                time.sleep(1.0)
                health = window.evaluate_js('window.__smokeHealth || ""')
                word_state = ''
                try:
                    c = api._get_client()
                    bs = c.get('/api/batches').json().get('batches', [])
                    for bb in bs:
                        gd = c.get('/api/batches/' + bb['id']).json()
                        for gg in gd.get('groups', []):
                            rr = c.get('/api/batches/' + bb['id'] + '/groups/' + gg['id'] + '/word/qwen3')
                            if rr.status_code == 200 and rr.content[:2] == b'PK':
                                word_state = 'ok:%d' % len(rr.content)
                                break
                        if word_state:
                            break
                    if not word_state:
                        word_state = 'no qwen3 output found'
                except Exception as e:
                    word_state = 'ERR ' + repr(e)
                line = 'SMOKE ' + repr({'title': title, 'has_bridge': has_bridge, 'health': health, 'word': word_state})
                try:
                    print(line, flush=True)
                except Exception:
                    pass
                try:
                    (APP_DIR / '_desktop_smoke.txt').write_text(line, encoding='utf-8')
                except Exception:
                    pass
            except Exception as e:
                try:
                    print('SMOKE_ERROR', repr(e), flush=True)
                except Exception:
                    pass
            try:
                window.destroy()
            except Exception:
                pass

        threading.Thread(target=probe, daemon=True).start()

    webview.start(gui='edgechromium', private_mode=True)


if __name__ == '__main__':
    main()
