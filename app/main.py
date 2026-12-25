from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import asr_models, config, dedupe, maintenance, pipeline, translation_cache, translation_compare, vram
from .consensus import apply_engine_to_conflicts, public_conflicts, resolve_unit, write_consensus_files
from .subtitle_export import export_group_subtitles
from .store import atomic_write_json, store

ROOT_DIR = config.ROOT_DIR
STATIC_DIR = ROOT_DIR / 'app' / 'static'
config.init_settings()
try:
    # A previous app process may have been closed while a batch was running.
    # Mark those stale 'processing' batches as resumable before serving the UI.
    pipeline.recover_interrupted()
except Exception:
    pass
try:
    # Drop regenerable leftovers (finished groups' prepared.wav, stale chunk
    # checkpoints, oversized logs, orphaned uploads) so the data folder does
    # not keep growing across daily use.
    maintenance.sweep()
except Exception:
    pass

app = FastAPI(title='Audio Story Studio', version='0.3.0')


@app.middleware('http')
async def no_cache_middleware(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.startswith('/api/') or path == '/':
        response.headers['Cache-Control'] = 'no-store'
        response.headers['Pragma'] = 'no-cache'
    elif path.startswith('/static/'):
        response.headers['Cache-Control'] = 'no-cache, max-age=0, must-revalidate'
    return response


@app.get('/')
def index():
    return FileResponse(STATIC_DIR / 'index.html')


if STATIC_DIR.exists():
    app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _settings_payload(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    s = settings or config.load_settings()
    out = config.public_settings(s)
    # Opening settings forces a rescan so freshly added model files always appear.
    models = asr_models.discover_models(s, force=True)
    for m in models:
        # 显存需求：优先本机实测校准，否则按模型大小/精度估算
        m['vram_mb'] = vram.estimate_model_vram(m['id'], s)
        m['vram_calibrated'] = vram.has_calibration(m['id'], str(m.get('backend') or ''), s)
    out['asr_models'] = models
    out['asr_models_dir'] = str(asr_models.models_dir(s))
    out['asr_preflight'] = vram.preflight(s)
    out['chickenrice_models'] = [{'id': m['id'], 'label': m.get('label') or m['id'], 'path': m.get('path')}
                                  for m in asr_models.chickenrice_models(s)]
    out['translation_cache_size'] = translation_cache.size()
    return out


@app.get('/api/settings')
def get_settings():
    return _settings_payload()


@app.put('/api/settings')
def put_settings(payload: dict[str, Any] = Body(...)):
    allowed = set(config.DEFAULT_SETTINGS.keys())
    clean: dict[str, Any] = {}
    for k, v in payload.items():
        if k == 'deepseek_api_key':
            if v:
                clean[k] = str(v).strip()
        elif k == 'local_llm_api_key':
            if v:
                clean[k] = str(v).strip()
        elif k == 'custom_llm_api_key':
            if v:
                clean[k] = str(v).strip()
        elif k in ('summary_deepseek_api_key', 'summary_custom_llm_api_key', 'summary_local_llm_api_key'):
            if v:
                clean[k] = str(v).strip()
        elif k == 'clear_api_key':
            if v:
                clean[k] = True
        elif k == 'clear_local_api_key':
            if v:
                clean[k] = True
        elif k == 'clear_custom_api_key':
            if v:
                clean[k] = True
        elif k in ('clear_summary_deepseek_api_key', 'clear_summary_custom_llm_api_key', 'clear_summary_local_llm_api_key'):
            if v:
                clean[k] = True
        elif k in allowed:
            clean[k] = v
    s = config.load_settings()
    s.update({k: v for k, v in clean.items() if k in allowed})
    if clean.get('clear_api_key'):
        s['deepseek_api_key'] = ''
    if clean.get('clear_local_api_key'):
        s['local_llm_api_key'] = ''
    if clean.get('clear_custom_api_key'):
        s['custom_llm_api_key'] = ''
    if clean.get('clear_summary_deepseek_api_key'):
        s['summary_deepseek_api_key'] = ''
    if clean.get('clear_summary_custom_llm_api_key'):
        s['summary_custom_llm_api_key'] = ''
    if clean.get('clear_summary_local_llm_api_key'):
        s['summary_local_llm_api_key'] = ''
    # Custom models discovered under models/ become valid engine ids too.
    valid_ids = asr_models.engine_ids(s)
    if 'asr_engines' in clean:
        picked: list[str] = []
        for e in clean.get('asr_engines') or []:
            if e in valid_ids and e not in picked:
                picked.append(e)
        if not picked:
            raise HTTPException(400, '至少启用一个 ASR 模型')
        s['asr_engines'] = picked
    else:
        es = [e for e in (s.get('asr_engines') or []) if e in valid_ids]
        if not es:
            es = [e for e in ('qwen3', 'whisper') if e in valid_ids]
        s['asr_engines'] = es
    if s.get('primary_engine') not in (s.get('asr_engines') or []):
        s['primary_engine'] = (s.get('asr_engines') or ['whisper'])[0]
    if s.get('secondary_engine') not in ('', None) and s['secondary_engine'] not in valid_ids:
        s['secondary_engine'] = ''
    if s.get('secondary_engine') and s['secondary_engine'] == s.get('primary_engine'):
        raise HTTPException(400, '主 ASR 和校验 ASR 不能选择同一个引擎；只跑一个请把 ASR 次数设为 1。')
    if s.get('secondary_engine') and s['secondary_engine'] not in (s.get('asr_engines') or []):
        s['asr_engines'] = list(dict.fromkeys(list(s.get('asr_engines') or []) + [s['secondary_engine']]))
    norm = config.normalize_batch_options(s)
    for k, v in norm.items():
        s[k] = v
    config.save_settings(s)
    asr_models.invalidate_discover_cache()
    return _settings_payload(s)


@app.post('/api/open-models-dir')
def open_models_dir():
    ok, info = asr_models.open_models_folder(config.load_settings())
    if not ok:
        raise HTTPException(500, info)
    return {'ok': True, 'path': info}


@app.post('/api/pick-folder')
def pick_folder():
    try:
        path = _pick_folder_native()
        return {'path': path}
    except Exception as e:
        return JSONResponse(status_code=500, content={'detail': str(e)})


def _pick_folder_native() -> str | None:
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes

    class BROWSEINFOW(ctypes.Structure):
        _fields_ = [
            ('hwndOwner', wintypes.HWND),
            ('pidlRoot', ctypes.c_void_p),
            ('pszDisplayName', wintypes.LPWSTR),
            ('lpszTitle', wintypes.LPCWSTR),
            ('ulFlags', wintypes.UINT),
            ('lpfn', ctypes.c_void_p),
            ('lParam', wintypes.LPARAM),
            ('iImage', ctypes.c_int),
        ]

    shell32 = ctypes.windll.shell32
    ole32 = ctypes.windll.ole32
    try:
        ole32.CoInitialize(None)
    except Exception:
        pass
    shell32.SHBrowseForFolderW.restype = ctypes.c_void_p
    shell32.SHBrowseForFolderW.argtypes = [ctypes.POINTER(BROWSEINFOW)]
    shell32.SHGetPathFromIDListW.restype = wintypes.BOOL
    shell32.SHGetPathFromIDListW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR]
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    buf = ctypes.create_unicode_buffer(260)
    bi = BROWSEINFOW()
    bi.hwndOwner = None
    bi.pszDisplayName = ctypes.cast(buf, wintypes.LPWSTR)
    bi.lpszTitle = '选择音频文件夹'
    bi.ulFlags = 0x0001 | 0x0040 | 0x0010
    pidl = shell32.SHBrowseForFolderW(ctypes.byref(bi))
    if not pidl:
        return None
    pathbuf = ctypes.create_unicode_buffer(1024)
    shell32.SHGetPathFromIDListW(pidl, pathbuf)
    ole32.CoTaskMemFree(pidl)
    return pathbuf.value or None


# ---------------------------------------------------------------------------
# Batches: scan / upload / list / detail
# ---------------------------------------------------------------------------

def _expanded_audio_paths(raw_paths: list[str]) -> list[str]:
    """Expand dropped files and folders into an explicit audio file list."""
    out: list[str] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        try:
            key = str(p.resolve()).casefold()
        except Exception:
            key = str(p).casefold()
        if key in seen:
            return
        seen.add(key)
        out.append(str(p.resolve()))

    for raw in raw_paths:
        try:
            p = Path(str(raw).strip().strip('"')).expanduser()
        except Exception:
            continue
        try:
            if p.is_file():
                if p.suffix.lower() in dedupe.AUDIO_EXT:
                    add(p)
            elif p.is_dir():
                for f in dedupe.scan_audio_files(p):
                    add(Path(f['path']))
        except Exception:
            continue
    return out


def _start_file_list_scan(raw_paths: list[str], name: str, auto: bool) -> dict[str, Any]:
    files = _expanded_audio_paths(raw_paths)
    if not files:
        raise HTTPException(400, '拖入的文件里没有找到支持的音频文件')
    try:
        base = Path(os.path.commonpath([str(Path(p).parent) for p in files]))
    except Exception:
        base = Path(files[0]).parent
    if not name:
        if len(raw_paths) == 1:
            rp = Path(str(raw_paths[0]))
            name = (rp.name or rp.stem) if rp.is_dir() else (rp.stem or rp.name)
        elif len(files) == 1:
            name = Path(files[0]).stem
        else:
            name = f'拖入的 {len(files)} 个音频'
    b = store.new_batch(name or '音频文件', str(base), kind='files')
    b['file_paths'] = files
    b['status'] = 'queued_scan'
    store.save(b)
    ok = pipeline.submit_scan(b['id'], auto_process=auto)
    if not ok:
        raise HTTPException(409, '这个批次已经在运行')
    return {'id': b['id']}


@app.post('/api/batches/scan')
def scan_batch(payload: dict[str, Any] = Body(...)):
    auto = bool(payload.get('auto_process', False))
    name = str(payload.get('name') or '').strip()
    raw_paths = payload.get('paths')
    if raw_paths is not None:
        if not isinstance(raw_paths, list) or not raw_paths:
            raise HTTPException(400, '请拖入音频文件或文件夹')
        return _start_file_list_scan([str(x) for x in raw_paths], name, auto)
    path = str(payload.get('path') or '').strip().strip('"')
    if not path:
        raise HTTPException(400, '请填写音频文件夹路径')
    p = Path(path).expanduser()
    if p.is_file():
        return _start_file_list_scan([str(p)], name, auto)
    if not p.exists() or not p.is_dir():
        raise HTTPException(400, f'文件夹不存在：{path}')
    name = name or p.name or '音频文件夹'
    b = store.new_batch(name, str(p.resolve()), kind='path')
    b['status'] = 'queued_scan'
    store.save(b)
    ok = pipeline.submit_scan(b['id'], auto_process=auto)
    if not ok:
        raise HTTPException(409, '这个批次已经在运行')
    return {'id': b['id']}


@app.post('/api/batches/create-upload')
def create_upload(payload: dict[str, Any] = Body(...)):
    name = str(payload.get('name') or '').strip() or '上传的音频文件夹'
    b = store.new_batch(name, '', kind='upload')
    b['source'] = str(config.UPLOADS_DIR / b['id'])
    Path(b['source']).mkdir(parents=True, exist_ok=True)
    b['status'] = 'uploading'
    store.save(b)
    return {'id': b['id']}


def _safe_rel(rel: str) -> list[str]:
    rel = (rel or '').replace('\\', '/').strip('/')
    parts = [p for p in rel.split('/') if p not in ('', '.')]
    if not parts or any(p == '..' or ':' in p for p in parts):
        raise HTTPException(400, '非法的相对路径')
    return parts


@app.post('/api/batches/{bid}/upload')
async def upload_file(bid: str, rel: str = Query(...), file: UploadFile = File(...)):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if b.get('kind') != 'upload':
        raise HTTPException(400, '不是上传类型的批次')
    parts = _safe_rel(rel)
    base = (config.UPLOADS_DIR / bid).resolve()
    dest = (base / Path(*parts)).resolve()
    if base not in dest.parents:
        raise HTTPException(400, '非法的上传路径')
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dest.open('wb') as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    await file.close()
    return {'ok': True, 'rel': '/'.join(parts), 'size': size}


@app.post('/api/batches/{bid}/scan-uploaded')
def scan_uploaded(bid: str, payload: dict[str, Any] = Body(default={})):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if b.get('kind') != 'upload':
        raise HTTPException(400, '不是上传类型批次')
    if pipeline.is_running(bid):
        raise HTTPException(409, '正在进行中')
    b['status'] = 'queued_scan'
    store.save(b)
    auto = bool(payload.get('auto_process', False))
    if not pipeline.submit_scan(bid, auto_process=auto):
        raise HTTPException(409, '正在排队')
    return {'ok': True, 'id': bid}


def _batch_brief(b: dict[str, Any]) -> dict[str, Any]:
    return {
        'id': b.get('id'), 'name': b.get('name'), 'status': b.get('status'),
        'source': b.get('source'), 'kind': b.get('kind'), 'created_at': b.get('created_at'),
        'progress': b.get('progress'), 'stats': b.get('stats'), 'error': b.get('error'),
        'notice': b.get('notice'), 'running': pipeline.is_running(b.get('id', '')),
    }


@app.get('/api/batches')
def list_batches():
    bs = store.list()
    return {'batches': [_batch_brief(b) for b in bs]}


def _group_outputs(bid: str, gid: str) -> list[dict[str, Any]]:
    gd = store.group_dir(bid, gid)
    if not gd.exists():
        return []
    items = []
    for p in sorted(gd.glob('*')):
        if p.is_file() and p.name != 'prepared.wav':
            items.append({'name': p.name, 'size': p.stat().st_size,
                          'url': f'/api/batches/{bid}/groups/{gid}/files/{p.name}'})
    return items


@app.get('/api/batches/{bid}')
def get_batch(bid: str):
    out = store.snapshot(bid)
    if out is None:
        raise HTTPException(404, '批次不存在')
    out['running'] = pipeline.is_running(bid)
    _settings = config.load_settings()
    out['options'] = config.get_batch_options(out, _settings)
    for g in out.get('groups', []):
        g['outputs'] = _group_outputs(bid, g['id'])
    # Read-only detection: older builds compared a normal ASR's Japanese text
    # against a translate-only model's Chinese output, marking every unit as a
    # conflict.  Such legacy groups need one re-process (new pipeline code will
    # rebuild their consensus without raw conflicts and regenerate the cards).
    try:
        _legacy = False
        for g in out.get('groups', []):
            cp = store.group_dir(bid, g['id']) / 'consensus.json'
            if not cp.exists():
                continue
            try:
                c = json.loads(cp.read_text(encoding='utf-8'))
            except Exception:
                continue
            if not isinstance(c, dict) or c.get('comparison_enabled') is False:
                continue
            _pe = str(c.get('primary_engine') or '')
            _se = str(c.get('secondary_engine') or '')
            if (_se and asr_models.is_translate_only(_se, _settings)) or (_pe and asr_models.is_translate_only(_pe, _settings)):
                _legacy = True
                break
        if _legacy:
            out['mixed_compare_legacy'] = True
    except Exception:
        pass
    return out


@app.get('/api/batches/{bid}/groups/{gid}')
def get_group(bid: str, gid: str):
    b = store.snapshot(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    gd = store.group_dir(bid, gid)
    out: dict[str, Any] = {'group': g, 'outputs': _group_outputs(bid, gid)}
    try:
        cp = gd / 'consensus.json'
        if cp.exists():
            c = json.loads(cp.read_text(encoding='utf-8'))
            out['consensus'] = c
            out['conflicts'] = public_conflicts(c)
        sp = gd / 'story.json'
        if sp.exists():
            out['story'] = json.loads(sp.read_text(encoding='utf-8'))
        qp = gd / 'translation_qa.json'
        if qp.exists():
            out['translation_qa'] = json.loads(qp.read_text(encoding='utf-8'))
        tp = gd / 'translation.json'
        if tp.exists():
            out['translation_items'] = json.loads(tp.read_text(encoding='utf-8')).get('items', [])
        xp = gd / 'translation_compare.json'
        if xp.exists():
            out['translation_compare'] = json.loads(xp.read_text(encoding='utf-8'))
    except Exception:
        pass
    return out


@app.get('/api/batches/{bid}/groups/{gid}/audio')
def group_audio(bid: str, gid: str):
    """Serve the representative audio for in-page conflict review (supports Range seeks)."""
    import mimetypes
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    p = Path(str(g.get('representative', {}).get('path') or ''))
    if not p.exists() or not p.is_file():
        raise HTTPException(404, '音频文件不存在')
    mt = mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
    return FileResponse(str(p), media_type=mt, headers={'Accept-Ranges': 'bytes'})


@app.get('/api/batches/{bid}/groups/{gid}/files/{name}')
def group_file(bid: str, gid: str, name: str):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if Path(name).name != name:
        raise HTTPException(400, '非法文件名')
    gd = store.group_dir(bid, gid).resolve()
    p = (gd / name).resolve()
    if gd not in p.parents or not p.exists():
        raise HTTPException(404, '文件不存在')
    return FileResponse(str(p), filename=name)


@app.get('/api/batches/{bid}/groups/{gid}/word/{engine}')
def group_asr_word(bid: str, gid: str, engine: str):
    """Download a Word .docx transcript for an ASR engine/model result."""
    if not engine or Path(engine).name != engine or '..' in engine or len(engine) > 200:
        raise HTTPException(404, '不支持的识别引擎')
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    p = store.group_dir(bid, gid) / f'asr_{engine}.json'
    if not p.exists():
        raise HTTPException(404, '还没有这个引擎的识别结果')
    try:
        payload = json.loads(p.read_text(encoding='utf-8'))
        from .word_export import build_asr_docx
        data = build_asr_docx(payload, str(g.get('title') or (g.get('representative') or {}).get('rel') or gid))
    except Exception as e:
        raise HTTPException(500, f'生成 Word 文档失败: {e}')
    fname = f'{gid}_{engine}_asr.docx'
    return Response(data, media_type='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                    headers={'Content-Disposition': f'attachment; filename="{fname}"'})


@app.post('/api/batches/{bid}/options')
def set_batch_options(bid: str, payload: dict[str, Any] = Body(...)):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '正在处理，不能修改选项')
    settings = config.load_settings()
    old = config.get_batch_options(b, settings)
    merged = dict(old)
    for k in ('asr_count', 'asr_compare', 'translation_provider', 'do_summary', 'summary_provider'):
        if k in payload:
            merged[k] = payload[k]
    new = config.normalize_batch_options(merged)
    valid_ids = set(asr_models.engine_ids(settings))
    enabled = [e for e in (settings.get('asr_engines') or []) if e in valid_ids]
    if new['asr_count'] == 2 and len(enabled) < 2:
        raise HTTPException(400, '选择了 2 次 ASR，但设置里只启用了 1 个 ASR 模型。请先在设置里选两个不同模型，或把 ASR 次数改为 1。')
    if old == new:
        b['options'] = new
        store.save(b)
        return {'ok': True, 'changed': False, 'options': new}
    b['options'] = new

    if (old.get('asr_count') != new.get('asr_count')) or (old.get('asr_compare') != new.get('asr_compare')):
        level = 'asr'
    elif old.get('translation_provider') != new.get('translation_provider'):
        level = 'translate'
    else:
        level = 'summary'

    for g in b.get('groups', []):
        gd = store.group_dir(bid, g['id'])
        stages = g.setdefault('stages', {})
        names: list[str] = []
        if level == 'asr':
            for k in ('consensus', 'conflict_translate', 'translate', 'summary', 'chickenrice_compare'):
                stages.pop(k, None)
            names = ['consensus.json', 'conflicts.json', 'original.srt', 'translated.srt', 'bilingual.srt',
                     'translation.json', 'translation_qa.json', 'translation_compare.json', 'story.json', 'story.md']
            g['stats'] = {}
            g['conflict_count'] = 0
            g['agreement_rate'] = None
        elif level == 'translate':
            for k in ('conflict_translate', 'translate', 'summary', 'chickenrice_compare'):
                stages.pop(k, None)
            names = ['translated.srt', 'bilingual.srt', 'translation.json', 'translation_qa.json',
                     'translation_compare.json', 'story.json', 'story.md']
            g.get('stats', {}).pop('translation', None)
            # force translating candidate conflicts again with the new provider
            cp = gd / 'consensus.json'
            if cp.exists():
                try:
                    c = json.loads(cp.read_text(encoding='utf-8'))
                    for u in c.get('units', []):
                        u.pop('primary_text_zh', None)
                        u.pop('secondary_text_zh', None)
                    write_consensus_files(gd, c)
                except Exception:
                    pass
        else:  # only summary toggle / summary provider changed
            stages.pop('summary', None)
            names = ['story.json', 'story.md']
        for fn in names:
            try:
                p = gd / fn
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        g['title'] = None
        g['status'] = 'pending'
        g['error'] = None
        store.log(bid, f'{g["id"]}: 选项变更（{level}）→ 已清空对应下游阶段')
    b['status'] = 'ready'
    b['error'] = None
    b['notice'] = '选项已更新，点击“继续处理”重新运行受影响的阶段。'
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    b['stats']['done'] = 0
    b['stats']['failed'] = 0
    if level == 'asr':
        b['stats']['conflicts'] = 0
    store.log(bid, '批次选项已更新: ' + json.dumps(new, ensure_ascii=False))
    store.save(b)
    return {'ok': True, 'changed': True, 'options': new, 'invalidated': level}


@app.post('/api/batches/{bid}/process')
def process_batch(bid: str):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        return {'ok': True, 'already_running': True}
    if b.get('status') in ('uploading', 'queued_scan', 'scanning'):
        raise HTTPException(409, '还在扫描或上传中')
    if not b.get('groups'):
        raise HTTPException(400, '还没有可处理的音频')
    b['status'] = 'queued'
    b['notice'] = None
    store.save(b)
    if not pipeline.submit_process(bid):
        raise HTTPException(409, '已经在运行')
    return {'ok': True}


@app.post('/api/batches/{bid}/rescan')
def rescan_batch(bid: str):
    """Re-run scanning for a batch whose scan failed / was interrupted."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '正在运行，不能重新扫描')
    if b.get('kind') not in ('path', 'files', 'upload'):
        raise HTTPException(400, '该批次类型不支持重新扫描')
    b['status'] = 'queued_scan'
    b['error'] = None
    b['notice'] = None
    store.save(b)
    if not pipeline.submit_scan(b['id'], auto_process=False):
        raise HTTPException(409, '正在排队')
    return {'ok': True}


@app.post('/api/batches/{bid}/end')
def end_batch(bid: str):
    """Manually finish a task: stop if running and mark ended, keeping results.

    Useful when some groups failed and the batch would otherwise stay 'partial'
    forever; the user can acknowledge completion instead of being nagged to resume.
    """
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    _was_running = pipeline.is_running(bid)
    if _was_running:
        pipeline.request_cancel(bid)
    # On a finished batch the user may have proofread only SOME translation-level
    # compare items.  Ending accepts the default for every still-unreviewed item:
    # the text translation of the MAIN ASR original (the left-hand card) becomes
    # the final subtitle text.  Items already reviewed keep the user's choice.
    auto_accepted = 0
    if not _was_running:
        for _g in b.get('groups', []):
            _gd = store.group_dir(bid, str(_g.get('id') or ''))
            _cp = _gd / 'translation_compare.json'
            if not _cp.exists():
                continue
            try:
                _cmp = json.loads(_cp.read_text(encoding='utf-8'))
                _n = translation_compare.auto_accept_unreviewed(_cmp)
                if _n:
                    _cp.write_text(json.dumps(_cmp, ensure_ascii=False, indent=2), encoding='utf-8')
                    auto_accepted += _n
            except Exception:
                continue
    b['manual_ended'] = True
    b['status'] = 'ended'
    b['error'] = None
    b['notice'] = ('已手动结束任务：保留已完成的结果；失败/未处理部分不再自动继续。如需补跑可点「继续处理」。'
                   + (f' 字幕校对中未确认的 {auto_accepted} 条已自动沿用主 ASR 的译文（左侧）。' if auto_accepted else ''))
    b['progress'] = {'phase': 'ended', 'done': 0, 'total': 0, 'message': b['notice']}
    store.log(bid, '用户手动结束任务' + (f'；自动沿用主 ASR 译文 {auto_accepted} 条' if auto_accepted else ''))
    store.save(b)
    return {'ok': True, 'status': 'ended', 'auto_accepted': auto_accepted}


@app.post('/api/batches/{bid}/cancel')
def cancel_batch(bid: str):
    """Stop a running batch: kills the current ASR worker at its next poll."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if not pipeline.request_cancel(bid):
        raise HTTPException(409, '该批次当前没有在运行，无法停止')
    store.log(bid, '用户请求停止本批次处理…')
    return {'ok': True}


@app.get('/api/batches/{bid}/log')
def get_log(bid: str):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    return {'log': store.read_log(bid, tail=300)}


@app.delete('/api/batches/{bid}')
def delete_batch(bid: str):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '正在运行，不能删除')
    store.delete(bid)
    return {'ok': True}


@app.post('/api/batches/{bid}/groups/{gid}/resolve')
def resolve_conflict(bid: str, gid: str, payload: dict[str, Any] = Body(...)):
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    unit_id = str(payload.get('unit_id') or payload.get('id') or '')
    choice = str(payload.get('choice') or '')
    text = payload.get('text')
    if not unit_id or not choice:
        raise HTTPException(400, '缺少 unit_id 或 choice')
    cp = store.group_dir(bid, gid) / 'consensus.json'
    if not cp.exists():
        raise HTTPException(400, '还没有共识结果')
    c = json.loads(cp.read_text(encoding='utf-8'))
    try:
        u = resolve_unit(c, unit_id, choice, text)
    except KeyError:
        raise HTTPException(404, '段落不存在')
    except ValueError as e:
        raise HTTPException(400, str(e))
    write_consensus_files(store.group_dir(bid, gid), c)
    g['conflict_count'] = int(c.get('stats', {}).get('unresolved') or 0)
    g.setdefault('stats', {})['consensus'] = c.get('stats')
    st = g.setdefault('stages', {})
    st.pop('translate', None)
    st.pop('summary', None)
    if g.get('status') == 'done':
        g['status'] = 'pending'
    else:
        g['status'] = 'pending'
    b['status'] = 'partial'
    b['notice'] = '已保存冲突裁决。请点击“继续处理”重新运行翻译和总结。'
    b['stats']['done'] = sum(1 for x in b.get('groups', []) if x.get('status') == 'done')
    b['stats']['conflicts'] = sum(int(x.get('conflict_count') or 0) for x in b.get('groups', []))
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    store.log(bid, f'{gid}: 人工裁决 {unit_id} -> {u.get("final_source")}')
    store.save(b)
    return {'ok': True, 'unit': u, 'stats': c.get('stats'), 'needs_reprocess': True}


@app.post('/api/batches/{bid}/groups/{gid}/translation-compare/resolve')
def resolve_translation_compare(bid: str, gid: str, payload: dict[str, Any] = Body(...)):
    """Choose the final subtitle text for one translation-level proofreading card."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '批次正在处理，等完成后才能修改译文选择')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    gd = store.group_dir(bid, gid)
    cp = gd / 'translation_compare.json'
    if not cp.exists():
        raise HTTPException(400, '还没有字幕校对对照结果')
    compare = json.loads(cp.read_text(encoding='utf-8'))
    item = translation_compare.find_item(compare, payload.get('item_id', payload.get('id')))
    if item is None:
        raise HTTPException(404, '字幕条目不存在')
    try:
        final_text = translation_compare.set_choice(item, str(payload.get('choice') or ''), payload.get('text'))
        translation_compare.write_final_translation(gd, item.get('id'), final_text)
    except ValueError as e:
        raise HTTPException(400, str(e))
    translation_compare.refresh_stats(compare)
    cp.write_text(json.dumps(compare, ensure_ascii=False, indent=2), encoding='utf-8')
    # The story summary was built from the old text — mark it for a redo.
    g.setdefault('stages', {}).pop('summary', None)
    try:
        export_group_subtitles(gd, b, g)
    except Exception:
        pass
    b['status'] = 'partial'
    b['notice'] = '已保存译文选择，最终中文字幕已更新。请点击“继续处理”重新生成故事总结。'
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    b['stats']['done'] = sum(1 for x in b.get('groups', []) if x.get('status') == 'done')
    store.log(bid, f'{gid}: 译文选择 #{item.get("id")} -> {item.get("final_source")}')
    store.save(b)
    return {'ok': True, 'item': item, 'stats': compare.get('stats'), 'needs_reprocess': True}


@app.post('/api/batches/{bid}/groups/{gid}/translation-compare/apply-all')
def apply_all_translation_compare(bid: str, gid: str, payload: dict[str, Any] = Body(...)):
    """Bulk-accept one side (translated / chickenrice) for EVERY cue in this group."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '批次正在处理，等完成后才能批量采用')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    gd = store.group_dir(bid, gid)
    if not (gd / 'translation_compare.json').exists():
        raise HTTPException(400, '还没有字幕校对对照结果')
    choice = str(payload.get('choice') or '')
    try:
        filled = translation_compare.apply_all_and_persist(gd, choice)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not filled:
        raise HTTPException(400, '本组该侧没有可采用的译文')
    g.setdefault('stages', {}).pop('summary', None)
    try:
        export_group_subtitles(gd, b, g)
    except Exception:
        pass
    label = '左侧译文' if choice == 'translated' else '右侧海南鸡饭直译'
    b['status'] = 'partial'
    b['notice'] = f'已一键采用{label}（{filled} 条），最终中文字幕已更新。请点击“继续处理”重新生成故事总结。'
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    b['stats']['done'] = sum(1 for x in b.get('groups', []) if x.get('status') == 'done')
    store.log(bid, f'{gid}: 一键采用 {choice} 译文 {filled} 条')
    store.save(b)
    return {'ok': True, 'filled': filled, 'choice': choice, 'needs_reprocess': True}


@app.post('/api/batches/{bid}/translation-compare/apply-all')
def apply_all_translation_compare_batch(bid: str, payload: dict[str, Any] = Body(...)):
    """Bulk-accept one side for every cue across the whole batch."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '批次正在处理，等完成后才能批量采用')
    choice = str(payload.get('choice') or '')
    if choice not in ('translated', 'chickenrice'):
        raise HTTPException(400, 'choice 必须是 translated 或 chickenrice')
    total = 0
    touched: list[str] = []
    for g in b.get('groups', []):
        gd = store.group_dir(bid, str(g.get('id') or ''))
        if not (gd / 'translation_compare.json').exists():
            continue
        try:
            n = translation_compare.apply_all_and_persist(gd, choice)
        except Exception:
            continue
        if n:
            g.setdefault('stages', {}).pop('summary', None)
            try:
                export_group_subtitles(gd, b, g)
            except Exception:
                pass
            total += n
            touched.append(g.get('id'))
    if not total:
        raise HTTPException(400, '本批没有可一键采用的字幕校对条目（可能未生成对照，或该侧为空）')
    label = '左侧译文' if choice == 'translated' else '右侧海南鸡饭直译'
    b['status'] = 'partial'
    b['notice'] = f'已整批一键采用{label}（{total} 条 / {len(touched)} 组），最终中文字幕已更新。请点击“继续处理”重新生成故事总结。'
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    b['stats']['done'] = sum(1 for x in b.get('groups', []) if x.get('status') == 'done')
    store.log(bid, f'整批一键采用 {choice} 译文（{len(touched)} 组 / {total} 条）')
    store.save(b)
    return {'ok': True, 'filled': total, 'groups': touched, 'choice': choice, 'needs_reprocess': True}


@app.post('/api/batches/{bid}/groups/{gid}/skip-summary')
def set_group_skip_summary(bid: str, gid: str, payload: dict[str, Any] = Body(...)):
    """Per-group one-shot flag: skip story summary for this group on the next 继续处理."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '批次正在处理，等完成后才能设置')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    skip = bool(payload.get('skip'))
    if skip:
        g['skip_summary'] = True
    else:
        g.pop('skip_summary', None)
    store.log(bid, f'{gid}: ' + ('勾选本次跳过故事总结' if skip else '取消本次跳过故事总结'))
    store.save(b)
    return {'ok': True, 'skip_summary': skip}


@app.post('/api/batches/{bid}/groups/{gid}/apply-asr')
def apply_asr_to_group(bid: str, gid: str, payload: dict[str, Any] = Body(...)):
    """Use one ASR engine's text for all reviewable conflicts in this group."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '批次正在处理，等完成后才能一键应用 ASR 字幕')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    engine = str(payload.get('engine') or '')
    cp = store.group_dir(bid, gid) / 'consensus.json'
    if not cp.exists():
        raise HTTPException(400, '还没有双 ASR 共识结果')
    c = json.loads(cp.read_text(encoding='utf-8'))
    try:
        changed = apply_engine_to_conflicts(c, engine)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not changed:
        raise HTTPException(400, '本组没有可一键应用的冲突')
    gd = store.group_dir(bid, gid)
    write_consensus_files(gd, c)
    g['conflict_count'] = int(c.get('stats', {}).get('unresolved') or 0)
    g.setdefault('stats', {})['consensus'] = c.get('stats')
    st = g.setdefault('stages', {})
    st.pop('translate', None)
    st.pop('summary', None)
    g['status'] = 'pending'
    g['error'] = None
    b['status'] = 'partial'
    b['notice'] = f'已一键应用 {engine} 字幕到本组全部冲突。请点击“继续处理”重新翻译与总结。'
    b['stats']['done'] = sum(1 for x in b.get('groups', []) if x.get('status') == 'done')
    b['stats']['conflicts'] = sum(int(x.get('conflict_count') or 0) for x in b.get('groups', []))
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    store.log(bid, f'{gid}: 一键应用 {engine} 字幕（{changed} 段冲突）')
    store.save(b)
    return {'ok': True, 'changed': changed, 'engine': engine, 'stats': c.get('stats'), 'needs_reprocess': True}


@app.post('/api/batches/{bid}/apply-asr')
def apply_asr_to_batch(bid: str, payload: dict[str, Any] = Body(...)):
    """Use one ASR engine's text for all reviewable conflicts across the batch."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    if pipeline.is_running(bid):
        raise HTTPException(409, '批次正在处理，等完成后才能一键应用 ASR 字幕')
    engine = str(payload.get('engine') or '')
    if not engine or Path(engine).name != engine or '..' in engine:
        raise HTTPException(400, '请选择要应用的 ASR 模型')
    total = 0
    groups_touched: list[str] = []
    for g in b.get('groups', []):
        cp = store.group_dir(bid, g.get('id', '')) / 'consensus.json'
        if not cp.exists():
            continue
        try:
            c = json.loads(cp.read_text(encoding='utf-8'))
            changed = apply_engine_to_conflicts(c, engine)
        except (ValueError, Exception):
            continue
        if not changed:
            continue
        write_consensus_files(store.group_dir(bid, g['id']), c)
        g['conflict_count'] = int(c.get('stats', {}).get('unresolved') or 0)
        g.setdefault('stats', {})['consensus'] = c.get('stats')
        st = g.setdefault('stages', {})
        st.pop('translate', None)
        st.pop('summary', None)
        g['status'] = 'pending'
        g['error'] = None
        total += changed
        groups_touched.append(g['id'])
    if not total:
        raise HTTPException(400, '本批没有可一键应用的冲突')
    b['status'] = 'partial'
    b['notice'] = f'已一键应用 {engine} 字幕到整批冲突。请点击“继续处理”重新翻译与总结。'
    b['stats']['done'] = sum(1 for x in b.get('groups', []) if x.get('status') == 'done')
    b['stats']['conflicts'] = sum(int(x.get('conflict_count') or 0) for x in b.get('groups', []))
    b['progress'] = {'phase': 'ready', 'done': 0, 'total': len(b.get('groups', [])), 'message': b['notice']}
    store.log(bid, f'一键应用 {engine} 字幕（全批 {len(groups_touched)} 组 / {total} 段冲突）')
    store.save(b)
    return {'ok': True, 'changed': total, 'groups': groups_touched, 'engine': engine, 'needs_reprocess': True}


@app.post('/api/batches/{bid}/groups/{gid}/export-subtitles')
def export_group_subtitles_to_audio(bid: str, gid: str):
    """Manually copy this group's final subtitles next to its source audio."""
    b = store.get(bid)
    if b is None:
        raise HTTPException(404, '批次不存在')
    g = next((x for x in b.get('groups', []) if x.get('id') == gid), None)
    if g is None:
        raise HTTPException(404, '音频组不存在')
    rec = export_group_subtitles(store.group_dir(bid, gid), b, g)
    if not rec.get('files'):
        raise HTTPException(400, '还没有字幕文件，或没有可写入的音频目录')
    store.log(bid, f'{gid}: 字幕已保存到音频文件夹（{len(rec["files"])} 个文件）')
    store.save(b)
    return {'ok': True, 'exported_subtitles': rec}


@app.post('/api/translation-cache/clear')
def clear_translation_cache():
    translation_cache.clear()
    return {'ok': True, 'size': 0}


@app.post('/api/maintenance/sweep')
def maintenance_sweep():
    """Manually clean regenerable runtime artifacts (never user results)."""
    return {'ok': True, **maintenance.sweep()}


@app.get('/api/health')
def health():
    s = config.load_settings()
    return {'ok': True, 'version': '0.3.0',
            'ffmpeg': s.get('ffmpeg_path'), 'ffprobe': s.get('ffprobe_path'),
            'asr_python': s.get('asr_python') or sys.executable}
