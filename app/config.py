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
    'secondary_engine': '',  # '' = auto (the other enabled engine); else qwen3 / whisper
    'asr_python': '',
    'asr_bootstrap_paths': [],
    'whisper_model_path': '',
    'whisper_device': 'cuda',
    'qwen_asr_dir': '',
    'qwen_aligner_dir': '',
    'custom_models_dir': '',       # empty = <app>/models (auto-discover Whisper .pt + Qwen3-ASR dirs)
    'asr_device': 'auto',           # auto | cuda | cpu for ALL local ASR backends
    'qwen_device': 'cuda',          # legacy per-engine override (if asr_device is empty)
    'whisper_device': 'cuda',       # legacy per-engine override
    'faster_whisper_compute_type': 'auto',  # auto | float16 | bfloat16 | int8_float16 | int8_bfloat16 | int8
    'qwen_batch_size': 4,
    # Customisable ASR VRAM tiers / warning thresholds
    'asr_tier_light_mb': 4500,
    'asr_tier_medium_mb': 8000,
    'asr_vram_warn_percent': 90,
    'asr_vram_reserve_mb': 512,
    'asr_model_vram_overrides': {},   # engine id -> custom VRAM estimate (MiB)
    'asr_model_tier_labels': {},      # engine id -> custom tier label (e.g. '轻档')

    'deepseek_api_key': '',
    'deepseek_base_url': 'https://api.deepseek.com',
    'deepseek_model': 'deepseek-v4-flash',
    'deepseek_temperature': 0.2,
    'custom_llm_base_url': '',      # independent OpenAI-compatible relay API (translation or summary)
    'custom_llm_model': '',
    'custom_llm_api_key': '',
    'custom_llm_temperature': 0.2,
    'chickenrice_model_id': '',     # '' = first discovered CT2 translate-zh model
    'chickenrice_compare': True,     # 翻译层对比：翻译后再跑海南鸡 v2 直译，逐句对照
    'translation_compare_threshold': 0.5,
    'translate_batch_chars': 5000,
    'translate_batch_cues': 40,
    'consensus_accept': 0.92,
    'consensus_minor': 0.72,
    'consensus_review': 0.5,       # only conflicts below this similarity need manual review
    'summary_chunk_chars': 5000,
    # Workflow options (defaults for new batches; each batch snapshots its own copy).
    'asr_count': 2,                 # 1 or 2
    'asr_compare': True,            # only meaningful when asr_count == 2
    'translation_provider': 'deepseek',  # deepseek | custom | local | none (ChickenRice direct is no longer a translation option)
    'do_summary': True,
    'summary_provider': 'deepseek',  # independent summary API: deepseek | custom | local
    # Independent summary API config (NOT shared with translation's API keys).
    'summary_deepseek_api_key': '',
    'summary_deepseek_base_url': 'https://api.deepseek.com',
    'summary_deepseek_model': 'deepseek-v4-flash',
    'summary_deepseek_temperature': 0.2,
    'summary_custom_llm_base_url': '',
    'summary_custom_llm_model': '',
    'summary_custom_llm_api_key': '',
    'summary_custom_llm_temperature': 0.2,
    'summary_local_llm_base_url': 'http://127.0.0.1:11434/v1',
    'summary_local_llm_model': '',
    'summary_local_llm_api_key': '',
    'summary_local_llm_temperature': 0.2,
    'local_llm_base_url': 'http://127.0.0.1:11434/v1',
    'local_llm_model': '',
    'local_llm_api_key': '',
    'local_llm_temperature': 0.2,
    'ffmpeg_path': '',
    'ffprobe_path': '',
    # Watch-folder auto ingest (see app/watcher.py).
    'watch_enabled': False,
    'watch_dir': '',
    'watch_auto_process': True,
    'watch_recursive': True,
    'watch_interval_seconds': 10,
    'watch_stable_seconds': 5,
    'max_upload_mb': 4096,
}

PATH_SETTING_KEYS = (
    'asr_python', 'whisper_model_path', 'qwen_asr_dir', 'qwen_aligner_dir',
    'ffmpeg_path', 'ffprobe_path', 'custom_models_dir',
)


def app_base_dir() -> Path:
    """The folder containing data/ (exe folder or source project root)."""
    return Path(DATA_DIR).resolve().parent


def resolve_setting_path(value: Any) -> Any:
    """Resolve a stored relative path against the app folder (portable copy)."""
    if not isinstance(value, str) or not value.strip():
        return value
    try:
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = app_base_dir() / p
        return str(p)
    except Exception:
        return value


def _resolve_portable_paths(settings: dict[str, Any]) -> dict[str, Any]:
    for k in PATH_SETTING_KEYS:
        if settings.get(k):
            settings[k] = resolve_setting_path(settings[k])
    vals = settings.get('asr_bootstrap_paths')
    if isinstance(vals, list):
        settings['asr_bootstrap_paths'] = [resolve_setting_path(v) for v in vals]
    return settings


def _portable_setting_value(value: Any) -> Any:
    """Store paths inside the app folder as relative paths so the folder can move."""
    if not isinstance(value, str) or not value.strip():
        return value
    try:
        base = app_base_dir().resolve()
        p = Path(value).expanduser().resolve()
        return str(p.relative_to(base))
    except Exception:
        return value


def _portable_path_values(settings: dict[str, Any]) -> None:
    for k in PATH_SETTING_KEYS:
        if settings.get(k):
            settings[k] = _portable_setting_value(settings[k])
    vals = settings.get('asr_bootstrap_paths')
    if isinstance(vals, list):
        settings['asr_bootstrap_paths'] = [_portable_setting_value(v) for v in vals]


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


def _migrate_summary_settings(data: dict[str, Any], raw: dict[str, Any]) -> None:
    """Seed the independent summary API config once from legacy shared settings.

    Older versions let summary reuse translation's LLM settings (summary_provider
    'inherit' or the same deepseek/custom/local config).  The first time a
    settings file without summary_* fields is loaded, copy the old values into
    the summary-specific keys; from then on the two configs are fully separate.
    """
    if 'summary_deepseek_api_key' not in raw:
        data['summary_deepseek_api_key'] = str(data.get('deepseek_api_key') or '')
        data['summary_deepseek_base_url'] = data.get('deepseek_base_url') or data['summary_deepseek_base_url']
        data['summary_deepseek_model'] = data.get('deepseek_model') or data['summary_deepseek_model']
        data['summary_deepseek_temperature'] = data.get('deepseek_temperature', data['summary_deepseek_temperature'])
        data['summary_custom_llm_base_url'] = str(data.get('custom_llm_base_url') or '')
        data['summary_custom_llm_model'] = str(data.get('custom_llm_model') or '')
        data['summary_custom_llm_api_key'] = str(data.get('custom_llm_api_key') or '')
        data['summary_custom_llm_temperature'] = data.get('custom_llm_temperature', data['summary_custom_llm_temperature'])
        data['summary_local_llm_base_url'] = data.get('local_llm_base_url') or data['summary_local_llm_base_url']
        data['summary_local_llm_model'] = str(data.get('local_llm_model') or '')
        data['summary_local_llm_api_key'] = str(data.get('local_llm_api_key') or '')
        data['summary_local_llm_temperature'] = data.get('local_llm_temperature', data['summary_local_llm_temperature'])
    if data.get('summary_provider') not in ('deepseek', 'custom', 'local'):
        data['summary_provider'] = 'deepseek'
    # ChickenRice v2 was removed from the translation-method options; legacy
    # saved values fall back to the normal DeepSeek text-translation config.
    if data.get('translation_provider') not in ('deepseek', 'custom', 'local', 'none'):
        data['translation_provider'] = 'deepseek'


def load_settings() -> dict[str, Any]:
    with _lock:
        data: dict[str, Any] = dict(DEFAULT_SETTINGS)
        raw: dict[str, Any] = {}
        try:
            if SETTINGS_FILE.exists():
                loaded = json.loads(SETTINGS_FILE.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    raw = loaded
                    data.update(raw)
        except Exception:
            pass
        _migrate_summary_settings(data, raw)
        return _resolve_portable_paths(data)


def save_settings(settings: dict[str, Any]) -> None:
    ensure_dirs()
    merged = dict(DEFAULT_SETTINGS)
    merged.update(settings)
    _portable_path_values(merged)
    with _lock:
        tmp = SETTINGS_FILE.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, SETTINGS_FILE)


def public_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    s = dict(settings or load_settings())
    key = s.pop('deepseek_api_key', '') or ''
    s['deepseek_api_key_set'] = bool(key)
    s['deepseek_api_key_hint'] = ('***' + key[-4:]) if key else ''
    lkey = s.pop('local_llm_api_key', '') or ''
    s['local_llm_api_key_set'] = bool(lkey)
    s['local_llm_api_key_hint'] = ('***' + lkey[-4:]) if lkey else ''
    ckey = s.pop('custom_llm_api_key', '') or ''
    s['custom_llm_api_key_set'] = bool(ckey)
    s['custom_llm_api_key_hint'] = ('***' + ckey[-4:]) if ckey else ''
    # Independent summary API keys: mask them too so they never reach the frontend.
    for field, shown in (('summary_deepseek_api_key', 'summary_deepseek_api_key'),
                         ('summary_custom_llm_api_key', 'summary_custom_llm_api_key'),
                         ('summary_local_llm_api_key', 'summary_local_llm_api_key')):
        skey = s.pop(field, '') or ''
        s[shown + '_set'] = bool(skey)
        s[shown + '_hint'] = ('***' + skey[-4:]) if skey else ''
    return s


def update_settings(payload: dict[str, Any]) -> dict[str, Any]:
    settings = load_settings()
    for key, value in payload.items():
        if key in ('deepseek_api_key', 'local_llm_api_key', 'custom_llm_api_key',
                   'summary_deepseek_api_key', 'summary_custom_llm_api_key', 'summary_local_llm_api_key'):
            if value:  # empty means keep the existing key
                settings[key] = str(value).strip()
            continue
        if key in DEFAULT_SETTINGS:
            settings[key] = value
    if payload.get('clear_api_key'):
        settings['deepseek_api_key'] = ''
    if payload.get('clear_local_api_key'):
        settings['local_llm_api_key'] = ''
    if payload.get('clear_custom_api_key'):
        settings['custom_llm_api_key'] = ''
    if payload.get('clear_summary_deepseek_api_key'):
        settings['summary_deepseek_api_key'] = ''
    if payload.get('clear_summary_custom_llm_api_key'):
        settings['summary_custom_llm_api_key'] = ''
    if payload.get('clear_summary_local_llm_api_key'):
        settings['summary_local_llm_api_key'] = ''
    for k, v in normalize_batch_options(settings).items():
        settings[k] = v
    save_settings(settings)
    return settings


def has_deepseek_key() -> bool:
    return bool(str(load_settings().get('deepseek_api_key') or '').strip())

def _as_bool(v: Any, default: bool = True) -> bool:
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ('', '0', 'false', 'no', 'off')
    return bool(v)


def normalize_batch_options(opts: dict[str, Any] | None) -> dict[str, Any]:
    """Validate/sanitise the five per-batch workflow options."""
    o = dict(opts or {})
    try:
        count = 2 if int(o.get('asr_count', 2)) >= 2 else 1
    except Exception:
        count = 2
    compare = _as_bool(o.get('asr_compare', True), True) and count == 2
    tp = str(o.get('translation_provider') or 'deepseek')
    if tp not in ('deepseek', 'custom', 'local', 'none'):
        tp = 'deepseek'  # legacy 'chickenrice' / invalid values fall back to DeepSeek text translation
    # Summary API is independent of translation; legacy 'inherit' maps to the
    # summary's own DeepSeek config (deepseek).
    sp = str(o.get('summary_provider') or 'deepseek')
    if sp not in ('deepseek', 'custom', 'local'):
        sp = 'deepseek'
    return {
        'asr_count': count,
        'asr_compare': compare,
        'translation_provider': tp,
        'do_summary': _as_bool(o.get('do_summary', True), True),
        'summary_provider': sp,
    }


def batch_options_from_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    s = settings or load_settings()
    return normalize_batch_options({
        'asr_count': s.get('asr_count', 2),
        'asr_compare': s.get('asr_compare', True),
        'translation_provider': s.get('translation_provider', 'deepseek'),
        'do_summary': s.get('do_summary', True),
        'summary_provider': s.get('summary_provider', 'deepseek'),
    })


def get_batch_options(batch: dict[str, Any], settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a batch's options, falling back to settings defaults for old batches."""
    opts = batch.get('options')
    if not isinstance(opts, dict):
        return batch_options_from_settings(settings)
    return normalize_batch_options(opts)
