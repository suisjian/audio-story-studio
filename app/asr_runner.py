from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import asr_models

ROOT = Path(__file__).resolve().parent.parent
WORKER = ROOT / 'asr_worker.py'


def asr_device(settings: dict[str, Any]) -> str:
    """Global local-ASR device mode: auto (CUDA if available else CPU), cuda or cpu."""
    mode = str(settings.get('asr_device') or 'auto').strip().lower()
    if mode not in ('auto', 'cuda', 'cpu'):
        mode = 'auto'
    return mode


def worker_config(engine: str, settings: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        'language': settings.get('source_language') or 'auto',
        'initial_prompt': settings.get('asr_initial_prompt') or '',
    }
    device = asr_device(settings)
    spec = asr_models.get_model(engine, settings) or {}
    backend = str(spec.get('backend') or engine)
    if backend == 'whisper':
        cfg.update({
            'whisper_model_path': spec.get('path') or settings.get('whisper_model_path') or '',
            'whisper_device': device,
        })
    if backend == 'qwen3':
        cfg.update({
            'qwen_asr_dir': spec.get('path') or settings.get('qwen_asr_dir') or '',
            'qwen_aligner_dir': settings.get('qwen_aligner_dir') or '',
            'qwen_device': device,
            'qwen_batch_size': max(1, min(8, int(settings.get('qwen_batch_size') or 4))),
            'qwen_max_new_tokens': 512,
        })
    if backend == 'faster_whisper':
        cfg.update({
            'fw_model_path': spec.get('path') or '',
            'fw_device': device,
            'fw_compute_type': str(settings.get('faster_whisper_compute_type') or 'auto'),
            'fw_task': str(spec.get('task') or 'transcribe'),
            'fw_beam_size': 1,
            'fw_vad_filter': False,
        })
    return cfg


def run_engine(batch_id: str, engine: str, jobs: list[dict[str, Any]], settings: dict[str, Any],
               manifest_dir: str | Path, on_event: Callable[[dict[str, Any]], None] | None = None,
               log: Callable[[str], None] | None = None,
               cancel_event: threading.Event | None = None, stall_timeout: int = 1800) -> int:
    """Spawn one ASR worker for the given engine and feed it a manifest of jobs.

    jobs: [{'id': group_id, 'audio': prepared_wav_path, 'out': result_json_path}]
    Returns the process exit code.
    """
    mdir = Path(manifest_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    backend = asr_models.backend_for(engine, settings) or engine
    manifest = {'backend': backend, 'engine': engine, 'config': worker_config(engine, settings), 'jobs': jobs}
    mpath = mdir / f'_asr_{engine}_manifest.json'
    mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')

    py = settings.get('asr_python') or sys.executable
    env = os.environ.copy()
    # whisper.load_audio() shells out to plain `ffmpeg`; make sure the configured
    # ffmpeg directory is on PATH for the worker (the app may run from any cwd).
    for key in ('ffmpeg_path', 'ffprobe_path'):
        p = str(settings.get(key) or '')
        d = os.path.dirname(p)
        if d and os.path.isdir(d):
            env['PATH'] = d + os.pathsep + env.get('PATH', '')
            break
    env['STORY_ASR_PATHS'] = json.dumps(settings.get('asr_bootstrap_paths') or [])
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    flags = 0x08000000 if os.name == 'nt' else 0
    cmd = [py, '-u', str(WORKER), '--manifest', str(mpath)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
                                env=env, bufsize=1, creationflags=flags)
    except Exception as e:
        if log:
            log(f'{engine}: 无法启动 ASR worker: {e}')
        return -1

    # The reader thread ONLY parses stdout and pushes items onto a queue; every
    # log/on_event callback runs on the CALLING (pipeline) thread below.  This
    # removes cross-thread mutation of the shared batch dict and prevents a
    # lingering reader from one engine writing into the next engine's progress.
    q: queue.Queue = queue.Queue()

    def reader():
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                line = line.rstrip('\r\n')
                if not line.strip():
                    continue
                ev = None
                if line.lstrip().startswith('{') and '"event"' in line:
                    try:
                        ev = json.loads(line)
                    except Exception:
                        ev = None
                q.put(('event', ev) if ev is not None else ('log', line))
        finally:
            try:
                proc.stdout.close()  # type: ignore[union-attr]
            except Exception:
                pass
            q.put(('eof', None))

    t = threading.Thread(target=reader, name=f'asr-{engine}-reader', daemon=True)
    t.start()

    activity = {'last': time.time()}

    def drain():
        while True:
            try:
                kind, payload = q.get_nowait()
            except queue.Empty:
                return
            if kind == 'eof':
                continue
            activity['last'] = time.time()
            if kind == 'log':
                if log:
                    log(f'[{engine}] {payload[:2000]}')
            elif kind == 'event' and on_event:
                try:
                    on_event(payload)
                except Exception as e:
                    if log:
                        log(f'{engine}: on_event error: {e}')

    def _kill():
        try:
            proc.kill()
        except Exception:
            pass

    cancelled = False
    stalled = False
    while True:
        drain()
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            _kill()
            break
        if proc.poll() is not None:
            drain()
            break
        if stall_timeout and (time.time() - activity['last']) > stall_timeout:
            stalled = True
            _kill()
            break
        time.sleep(0.2)
    try:
        proc.wait(timeout=10)
    except Exception:
        _kill()
    t.join(timeout=5)
    drain()
    if cancelled:
        if log:
            log(f'{engine}: 已按用户请求停止 worker')
        return -9
    if stalled:
        if log:
            log(f'{engine}: 超过 {stall_timeout}s 没有任何输出，判定为卡死，已终止 worker')
        return -8
    rc = proc.returncode
    return rc if rc is not None else -1
