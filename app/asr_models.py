from __future__ import annotations

"""Automatic discovery of ASR model options.

The built-in ids remain qwen3 and whisper for compatibility with existing
batches. Extra models placed in the app's models folder (or a directory
set via custom_models_dir) become additional, stable engine ids:

* a Qwen3-ASR model directory (config.json model_type qwen3_asr)
* a Whisper .pt checkpoint (openai-whisper)
* a CTranslate2 / faster-whisper model directory (config.json + model.bin)

The id is path-safe (usable in asr_<id>.json) and stable for a given path.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from . import config


def default_models_dir() -> Path:
    """models folder beside the app (parent of data), not inside a PyInstaller temp dir."""
    return Path(config.DATA_DIR).resolve().parent / 'models'


def models_dir(settings: dict[str, Any] | None = None) -> Path:
    s = settings if settings is not None else config.load_settings()
    raw = str(s.get('custom_models_dir') or '').strip()
    if raw:
        return Path(raw).expanduser()
    return default_models_dir()


def _norm(p: str | Path) -> str:
    try:
        return str(Path(p).resolve()).casefold()
    except Exception:
        return str(p).casefold()


def _slug(text: str) -> str:
    s = re.sub(r'[^0-9A-Za-z._-]+', '-', text or '').strip('._-')
    return s[:36] or 'model'


def _engine_id(prefix: str, path: Path, base: Path | None = None) -> str:
    # Hash the path RELATIVE to the models folder when known, so the same model
    # keeps the same id no matter where the app folder is placed (different drive,
    # a copy, an unzipped release).  Falls back to the absolute path only when the
    # model lives outside the models folder.
    try:
        if base is not None:
            rel = Path(path).resolve().relative_to(Path(base).resolve())
            key = str(rel).replace('\\', '/').lower()
        else:
            key = str(Path(path).resolve()).lower()
    except Exception:
        key = str(Path(path).resolve()).lower()
    h = hashlib.sha1(key.encode('utf-8', 'ignore')).hexdigest()[:6]
    # a file uses its filename stem, a model directory its directory name
    stem = path.stem if path.is_file() else path.name
    return f'{prefix}__{_slug(stem)}-{h}'


def _engine_prefix(eid: str) -> str:
    # strip the trailing -<6 hex> hash, leaving prefix__slug(stem)
    return re.sub(r'-[0-9a-f]{6}$', '', str(eid or ''))


def _is_qwen3_asr_dir(path: Path) -> bool:
    try:
        data = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    thinker = data.get('thinker_config') if isinstance(data.get('thinker_config'), dict) else {}
    mt = str(thinker.get('model_type') or data.get('model_type') or '').lower()
    return mt == 'qwen3_asr'


def _is_qwen3_aligner_dir(path: Path) -> bool:
    try:
        data = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    thinker = data.get('thinker_config') if isinstance(data.get('thinker_config'), dict) else {}
    mt = str(thinker.get('model_type') or data.get('model_type') or '').lower()
    return mt == 'qwen3_forced_aligner'


def _discover_models_uncached(settings: dict[str, Any] | None = None,
                    models_dir_override: str | Path | None = None) -> list[dict[str, Any]]:
    """Return built-in choices first, then models discovered in the models folder."""
    s = settings if settings is not None else config.load_settings()
    qwen_path = str(s.get('qwen_asr_dir') or '').strip()
    whisper_path = str(s.get('whisper_model_path') or '').strip()
    if not qwen_path:
        qp = default_models_dir() / 'Qwen3-ASR-1.7B'
        qwen_path = str(qp) if qp.exists() else ''
    aligner = str(s.get('qwen_aligner_dir') or '').strip()

    md = Path(models_dir_override) if models_dir_override is not None else models_dir(s)
    try:
        exists = md.is_dir()
    except OSError:
        exists = False
    try:
        configs = sorted(md.rglob('config.json')) if exists else []
    except OSError:
        configs = []
    # 自动配套 ForcedAligner：无需再单独填路径。如果设置里旧的路径失效，
    # 就在模型文件夹里找 thinker_config.model_type == qwen3_forced_aligner 的目录。
    if not aligner or not Path(aligner).exists():
        for cp in configs:
            try:
                if cp.is_file() and _is_qwen3_aligner_dir(cp.parent):
                    aligner = str(cp.parent.resolve())
                    break
            except Exception:
                continue

    # Built-in Qwen3 / Whisper choices appear ONLY when their model files actually
    # exist.  Previously they were added unconditionally, so a deleted weight folder
    # still lingered in the ASR dropdown forever (the reported confusion). Now that
    # the file is gone the option disappears too; re-adding it (or changing the
    # path) brings it back after a rescan.
    out: list[dict[str, Any]] = []
    if qwen_path and Path(qwen_path).exists():
        out.append({'id': 'qwen3', 'backend': 'qwen3', 'label': 'Qwen3-ASR 1.7B',
                    'path': qwen_path, 'custom': False, 'aligner': aligner})
    if whisper_path and Path(whisper_path).exists():
        out.append({'id': 'whisper', 'backend': 'whisper', 'label': 'Whisper large-v3',
                    'path': whisper_path, 'custom': False})
    seen: set[str] = set()
    for v in (qwen_path, whisper_path):
        if v and Path(v).exists():
            seen.add(_norm(v))

    if not exists:
        return out

    # Qwen3-ASR model directories. ForcedAligner has thinker_config.model_type
    # qwen3_forced_aligner and is deliberately excluded.
    for cp in configs:
        try:
            if not cp.is_file():
                continue
            d = cp.parent
            if not _is_qwen3_asr_dir(d):
                continue
            key = _norm(d)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                'id': _engine_id('qwen3', d, md), 'backend': 'qwen3',
                'label': 'Qwen3-ASR · ' + d.name,
                'path': str(d.resolve()), 'custom': True, 'aligner': aligner,
            })
        except Exception:
            continue


    # CTranslate2 / faster-whisper model directories (config.json + model.bin).
    # These are Whisper-family models run by faster-whisper instead of openai-whisper.
    # A model whose name contains translate-zh is the ChickenRice v2 ja->zh
    # direct-translation model (task=translate); its output is Chinese.
    for cp in configs:
        try:
            if not cp.is_file():
                continue
            d = cp.parent
            if _is_qwen3_asr_dir(d):
                continue
            model_bin = d / 'model.bin'
            if not model_bin.is_file():
                continue
            key = _norm(d)
            if key in seen:
                continue
            seen.add(key)
            low = d.name.lower()
            direct_zh = ('translate' in low and ('zh' in low or 'chickenrice' in low)) or 'chickenrice' in low
            out.append({
                'id': _engine_id('fw', d, md), 'backend': 'faster_whisper',
                'label': ('海南鸡饭 v2 · 日→中直译 (CT2)' if direct_zh else 'Faster-Whisper · ' + d.name),
                'path': str(d.resolve()), 'custom': True,
                'task': 'translate' if direct_zh else 'transcribe',
                'translate_capable': direct_zh,
            })
        except Exception:
            continue

    # OpenAI Whisper checkpoints (.pt). Only top-level-ish .pt files; skip
    # obvious helper/cache folders.
    try:
        pts = sorted(md.rglob('*.pt'))
    except OSError:
        pts = []
    for p in pts:
        try:
            if not p.is_file():
                continue
            if any(part.startswith('.') or part == '__pycache__' for part in p.parts):
                continue
            key = _norm(p)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                'id': _engine_id('whisper', p, md), 'backend': 'whisper',
                'label': 'Whisper · ' + p.stem,
                'path': str(p.resolve()), 'custom': True,
            })
        except Exception:
            continue
    return out


# discover_models() rglobs the (potentially multi-GB) models tree and parses every
# config.json.  get_model/is_translate_only/label_for/engine_ids all call it, and the
# UI polls get_batch repeatedly, so we cache the result.  The cache key includes the
# models folder mtime + the path settings, so adding a model directory or changing
# paths invalidates automatically; a force=True rescan (opening settings) and
# invalidate_discover_cache() (after saving settings) cover the rest.  Callers get
# copies so mutating the returned dicts never corrupts the cache.
_discover_lock = threading.Lock()
_discover_cache: list[dict[str, Any]] | None = None
_discover_cache_key: tuple | None = None


def _make_cache_key(s: dict[str, Any], md: Path) -> tuple:
    # Key = folder path + top-level mtime + a fingerprint of the top-level entries.
    # The entry fingerprint means ADDING or DELETING a model folder/file changes the
    # key even if the parent mtime were somehow unchanged, so a rescan picks it up.
    parts: list[str] = [str(md)]
    try:
        parts.append(str(md.stat().st_mtime_ns))
    except OSError:
        parts.append('nodir')
    try:
        entries = tuple(sorted((p.name + ('/' if p.is_dir() else '')) for p in md.iterdir()))
    except OSError:
        entries = ()
    parts.append(str(hash(entries)))
    return (tuple(parts), str(s.get('qwen_asr_dir') or ''),
            str(s.get('whisper_model_path') or ''), str(s.get('qwen_aligner_dir') or ''))


def invalidate_discover_cache() -> None:
    global _discover_cache, _discover_cache_key
    with _discover_lock:
        _discover_cache = None
        _discover_cache_key = None


def discover_models(settings: dict[str, Any] | None = None,
                    models_dir_override: str | Path | None = None,
                    force: bool = False) -> list[dict[str, Any]]:
    if models_dir_override is not None:
        return _discover_models_uncached(settings, models_dir_override)
    global _discover_cache, _discover_cache_key
    s = settings if settings is not None else config.load_settings()
    md = models_dir(s)
    key = _make_cache_key(s, md)
    with _discover_lock:
        if not force and _discover_cache is not None and _discover_cache_key == key:
            return [dict(m) for m in _discover_cache]
    out = _discover_models_uncached(s, None)
    with _discover_lock:
        _discover_cache = out
        _discover_cache_key = key
    return [dict(m) for m in out]


def engine_ids(settings: dict[str, Any] | None = None) -> list[str]:
    return [m['id'] for m in discover_models(settings)]


def resolve_engine(engine: str, settings: dict[str, Any] | None = None) -> str:
    """Map a stored engine id to the current discover id.  Handles the migration
    from the old absolute-path hash to the new relative-path hash: if the exact id
    is gone but exactly one current model shares its prefix__slug, use that.  When
    ambiguous (several same-named models) it is returned unchanged."""
    if not engine:
        return engine
    ids = [m['id'] for m in discover_models(settings)]
    if engine in ids:
        return engine
    pref = _engine_prefix(engine)
    cands = [i for i in ids if _engine_prefix(i) == pref]
    return cands[0] if len(cands) == 1 else engine


def get_model(engine: str, settings: dict[str, Any] | None = None) -> dict[str, Any] | None:
    ms = discover_models(settings)
    for m in ms:
        if m.get('id') == engine:
            return m
    pref = _engine_prefix(engine)
    cands = [m for m in ms if _engine_prefix(m.get('id')) == pref]
    return cands[0] if len(cands) == 1 else None


def backend_for(engine: str, settings: dict[str, Any] | None = None) -> str | None:
    m = get_model(engine, settings)
    if m:
        return str(m.get('backend') or '')
    if engine in ('qwen3', 'whisper'):
        return engine
    return None


def is_translate_only(engine: str, settings: dict[str, Any] | None = None) -> bool:
    """True for direct speech-translation models (e.g. ChickenRice v2 CT2).

    Such a model listens to the audio and emits Chinese directly; it does NOT
    produce a transcript in the source language, so its output cannot be
    compared character-by-character against a normal Japanese ASR transcript.
    """
    m = get_model(engine, settings)
    if not m:
        return False
    return bool(m.get('translate_capable')) or (m.get('backend') == 'faster_whisper' and m.get('task') == 'translate')


def label_for(engine: str, settings: dict[str, Any] | None = None) -> str:
    m = get_model(engine, settings)
    return str(m.get('label') or engine) if m else engine


def chickenrice_models(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Direct ja->zh CTranslate2 models usable as proofreading comparison candidates (and ASR verification)."""
    return [m for m in discover_models(settings)
            if m.get('backend') == 'faster_whisper' and m.get('translate_capable')]


def chickenrice_model(settings: dict[str, Any] | None = None) -> dict[str, Any] | None:
    s = settings if settings is not None else config.load_settings()
    ms = chickenrice_models(s)
    want = str(s.get('chickenrice_model_id') or '').strip()
    if want:
        for m in ms:
            if m.get('id') == want:
                return m
    return ms[0] if ms else None


def public_models(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Model choices for the settings UI (paths are useful for the advanced hint)."""
    return discover_models(settings)


def open_models_folder(settings: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Create (if needed) and open the ASR models folder in the OS file manager.

    Returns (ok, path_or_error).  The folder is the app's models folder beside
    data/ (or the legacy custom_models_dir override when set).
    """
    p = models_dir(settings).expanduser()
    try:
        p.mkdir(parents=True, exist_ok=True)
        p = p.resolve()
    except Exception as e:
        return False, f'无法创建模型文件夹: {e}'
    try:
        if os.name == 'nt':
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', str(p)])
        else:
            subprocess.Popen(['xdg-open', str(p)])
        return True, str(p)
    except Exception as e:
        return False, f'无法打开模型文件夹: {e}'
