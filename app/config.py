from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get('STORY_DATA_DIR') or (ROOT_DIR / 'data'))
SETTINGS_FILE = DATA_DIR / 'settings.json'
BATCHES_DIR = DATA_DIR / 'batches'
UPLOADS_DIR = DATA_DIR / 'uploads'

DEFAULT_SETTINGS: dict[str, Any] = {
    'source_language': 'ja',
    'target_language': 'zh',
    'asr_engines': ['whisper', 'qwen3'],
    'primary_engine': 'qwen3',
    'asr_python': '',
    'asr_bootstrap_paths': [],
    'whisper_model_path': '',
    'whisper_device': 'cuda',
    'qwen_asr_dir': '',
    'qwen_aligner_dir': '',
    'deepseek_api_key': '',
    'deepseek_base_url': 'https://api.deepseek.com',
    'deepseek_model': 'deepseek-v4-flash',
    'deepseek_temperature': 0.2,
    'translate_batch_chars': 5000,
    'translate_batch_cues': 40,
    'consensus_accept': 0.92,
    'consensus_minor': 0.72,
    'summary_chunk_chars': 5000,
    'ffmpeg_path': '',
    'ffprobe_path': '',
    'max_upload_mb': 4096,
}

_lock = threading.RLock()


def ensure_dirs() -> None:
    for p in (DATA_DIR, BATCHES_DIR, UPLOADS_DIR):
        p.mkdir(parents=True, exist_ok=True)


def _detect_ffmpeg_paths() -> None:
    settings = load_settings()
    changed = False
    if not settings.get('ffprobe_path'):
        found = shutil.which('ffprobe')
        if found:
            settings['ffprobe_path'] = found
            changed = True
    if not settings.get('ffmpeg_path'):
        found = shutil.which('ffmpeg')
        if found:
            settings['ffmpeg_path'] = found
            changed = True
    if changed:
        save_settings(settings)


def init_settings() -> dict[str, Any]:
    ensure_dirs()
    settings = load_settings()
    if not SETTINGS_FILE.exists():
        # Sensible defaults; environment detection does not overwrite explicit values.
        save_settings(settings)
        _detect_ffmpeg_paths()
        settings = load_settings()
    return settings


def load_settings() -> dict[str, Any]:
    with _lock:
        data: dict[str, Any] = dict(DEFAULT_SETTINGS)
        try:
            if SETTINGS_FILE.exists():
                raw = json.loads(SETTINGS_FILE.read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    data.update(raw)
        except Exception:
            pass
        return data


def save_settings(settings: dict[str, Any]) -> None:
    ensure_dirs()
    merged = dict(DEFAULT_SETTINGS)
    merged.update(settings)
    with _lock:
        tmp = SETTINGS_FILE.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, SETTINGS_FILE)


def public_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    s = dict(settings or load_settings())
    key = s.pop('deepseek_api_key', '') or ''
    s['deepseek_api_key_set'] = bool(key)
    s['deepseek_api_key_hint'] = ('***' + key[-4:]) if key else ''
    return s


def update_settings(payload: dict[str, Any]) -> dict[str, Any]:
    settings = load_settings()
    for key, value in payload.items():
        if key == 'deepseek_api_key':
            if value:  # empty means keep the existing key
                settings[key] = str(value).strip()
            continue
        if key in DEFAULT_SETTINGS:
            settings[key] = value
    if 'clear_api_key' in payload and payload.get('clear_api_key'):
        settings['deepseek_api_key'] = ''
    save_settings(settings)
    return settings


def has_deepseek_key() -> bool:
    return bool(str(load_settings().get('deepseek_api_key') or '').strip())