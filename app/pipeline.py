from __future__ import annotations

import json
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import asr_models, chickenrice_translate, config, vram
from . import consensus as consensus_mod
from . import dedupe
from .audio_analysis import analyze_channels, prepare_wav
from .asr_runner import run_engine
from .llm import LLMError, provider_label, provider_problem
from .store import atomic_write_json, now_iso, store
from .subtitles import make_srt, parse_srt
from .subtitle_export import export_group_subtitles
from .summarize import save_story, summarize_cues
from .translate import save_translation_outputs, translate_conflict_choices, translate_cues

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pipeline')
_guard = threading.Lock()
_running: set[str] = set()
_cancel_events: dict[str, threading.Event] = {}


class _StopRequested(Exception):
    """Internal: raised from a cooperative progress callback after Stop/End."""


def _claim(bid: str) -> bool:
    with _guard:
        if bid in _running:
            return False
        _running.add(bid)
        _cancel_events[bid] = threading.Event()
        return True


def _release(bid: str) -> None:
    with _guard:
        _running.discard(bid)
        _cancel_events.pop(bid, None)


def is_running(bid: str) -> bool:
    with _guard:
        return bid in _running


def request_cancel(bid: str) -> bool:
    """Ask a running batch to stop; the ASR worker is killed at its next poll."""
    with _guard:
        ev = _cancel_events.get(bid)
        if ev is None:
            return False
        ev.set()
        return True


def recover_interrupted() -> list[str]:
    """Mark batches left in 'processing'/'queued' by a previous app process as resumable.

    Pipeline threads live in memory only.  If the app window is closed, rebuilt or
    crashes while a batch is running, batch.json still says 'processing' even
    though no worker exists; the UI would then show '处理中…' forever with the
    button disabled.  On startup we turn those stale states into 'partial' with
    an explicit notice so the user can click “继续处理”.  Completed stages are
    kept; a stage that had not produced its result file yet runs again.
    """
    changed: list[str] = []
    try:
        batches = list(store.list())
    except Exception:
        return changed
    for b in batches:
        try:
            bid = str(b.get('id') or '')
            if not bid or is_running(bid):
                continue
            if b.get('status') not in ('processing', 'queued', 'scanning', 'queued_scan', 'uploading'):
                continue
            old_phase = str((b.get('progress') or {}).get('phase') or '')
            msg = '上次处理被中断（软件在运行中被关闭/重启）。已完成的阶段会保留，点击“继续处理”从未完成的阶段继续。'
            b['status'] = 'partial'
            b['error'] = None
            b['notice'] = msg
            p = b.setdefault('progress', {})
            p['phase'] = 'interrupted'
            p['done'] = 0
            p['total'] = 0
            p['message'] = msg
            store.save(b)
            store.log(bid, f'{msg}（中断时阶段: {old_phase}）')
            changed.append(bid)
        except Exception:
            continue
    return changed


def submit_scan(bid: str, auto_process: bool = False) -> bool:
    if not _claim(bid):
        return False
    _EXECUTOR.submit(_scan_and_maybe_process, bid, auto_process)
    return True


def submit_process(bid: str) -> bool:
    if not _claim(bid):
        return False
    _EXECUTOR.submit(_run_processing, bid)
    return True


def _scan_and_maybe_process(bid: str, auto_process: bool) -> None:
    try:
        ok = _scan_batch(bid)
        if ok and auto_process:
            _process_batch(bid)
    except Exception:
        b = store.get(bid)
        if b is not None:
            b['status'] = 'failed'
            b['error'] = traceback.format_exc()[-2000:]
            store.save(b)
    finally:
        _release(bid)


def _run_processing(bid: str) -> None:
    try:
        _process_batch(bid)
    except Exception:
        b = store.get(bid)
        if b is not None:
            b['status'] = 'failed'
            b['error'] = traceback.format_exc()[-2000:]
            store.save(b)
    finally:
        _release(bid)


def _set_progress(batch: dict[str, Any], phase: str, done: int = 0, total: int = 0, message: str = '') -> None:
    batch['progress'] = {'phase': phase, 'done': int(done), 'total': int(total), 'message': message}
    store.save(batch)


def _scan_batch(bid: str) -> bool:
    batch = store.get(bid)
    if batch is None:
        return False
    settings = config.load_settings()
    ffprobe = settings.get('ffprobe_path') or ''
    ffmpeg = settings.get('ffmpeg_path') or ''
    batch['status'] = 'scanning'
    batch['error'] = None
    _set_progress(batch, 'scan', 0, 0, '正在扫描文件夹…')
    src = Path(batch['source'])
    store.log(bid, f'扫描开始: {src}')
    explicit = [str(x) for x in (batch.get('file_paths') or []) if str(x).strip()]
    if explicit:
        # Single/multiple dropped audio files: scan only the explicit list, not
        # the whole neighbouring folder.
        files = []
        try:
            for sp in explicit:
                p = Path(sp).expanduser()
                if not p.is_file():
                    continue
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                if p.suffix.lower() not in dedupe.AUDIO_EXT or size < 1024:
                    continue
                try:
                    rel = str(p.resolve().relative_to(src.resolve())).replace('\\', '/')
                except Exception:
                    rel = str(p.resolve())
                files.append({'path': str(p.resolve()), 'rel': rel, 'size': size, 'name': p.name})
            files.sort(key=lambda f: f['rel'].lower())
        except Exception as e:
            batch['status'] = 'failed'
            batch['error'] = f'扫描失败: {e}'
            store.save(batch)
            return False
    else:
        if not src.exists() or not src.is_dir():
            batch['status'] = 'failed'
            batch['error'] = f'文件夹不存在: {src}'
            store.save(batch)
            return False
        try:
            # Uploaded batches live inside DATA_DIR, so don't skip the data tree for
            # them; only path-scanned batches should ignore our own runtime folder.
            extra_skip = [] if batch.get('kind') == 'upload' else [config.DATA_DIR]
            files = dedupe.scan_audio_files(src, extra_skip=extra_skip)
        except Exception as e:
            batch['status'] = 'failed'
            batch['error'] = f'扫描失败: {e}'
            store.save(batch)
            return False
    batch['stats']['files'] = len(files)
    if not files:
        batch['status'] = 'failed'
        batch['error'] = '没有找到支持的音频文件。'
        store.save(batch)
        return False
    _set_progress(batch, 'probe', 0, len(files), f'找到 {len(files)} 个音频，读取元数据与哈希…')
    items: list[dict[str, Any]] = []
    for i, f in enumerate(files, 1):
        p = f['path']
        info = dedupe.probe_audio(ffprobe, p)
        if not info:
            store.log(bid, f'跳过无法读取的文件: {f["rel"]}')
            continue
        try:
            h = dedupe.sha256_file(p)
        except Exception:
            h = None
        it = dict(f)
        it.update(info)
        it['sha256'] = h
        items.append(it)
        _set_progress(batch, 'probe', i, len(files), f'读取元数据 {i}/{len(files)}')
        store.log(bid, f'读取: {f["rel"]} ({info["duration"]:.1f}s, {info["channels"]}ch, {info["codec"]})')
    if not items:
        batch['status'] = 'failed'
        batch['error'] = '所有音频都无法读取（检查 ffprobe 路径和文件格式）。'
        store.save(batch)
        return False
    _set_progress(batch, 'dedupe', 0, len(items), '音频内容去重：时长窗口 + 包络/波形互相关…')
    try:
        groups = dedupe.build_groups(items, ffmpeg, progress=lambda m: store.log(bid, m))
    except Exception as e:
        batch['status'] = 'failed'
        batch['error'] = f'去重失败: {e}'
        store.save(batch)
        return False
    out_groups: list[dict[str, Any]] = []
    for i, grp in enumerate(groups, 1):
        rep = grp['representative']
        g = {
            'id': f'g{i:03d}',
            'status': 'pending',
            'representative': {
                'rel': rep['rel'], 'path': rep['path'], 'size': rep['size'],
                'duration': rep['duration'], 'channels': rep['channels'],
                'sample_rate': rep['sample_rate'], 'codec': rep['codec'],
                'bit_rate': rep.get('bit_rate', 0), 'sha256': rep.get('sha256'),
            },
            'members': [
                {'rel': m['rel'], 'size': m['size'], 'duration': m['duration'],
                 'codec': m.get('codec'), 'channels': m.get('channels')}
                for m in grp['members']
            ],
            'duplicate_links': _dup_links(grp),
            'stages': {},
            'stats': {},
            'errors': [],
            'error': None,
            'channel': None,
            'title': None,
        }
        out_groups.append(g)
    batch['groups'] = out_groups
    batch['stats'].update({'files': len(items), 'unique': len(out_groups),
                           'duplicates_removed': len(items) - len(out_groups),
                           'done': 0, 'failed': 0, 'conflicts': 0})
    batch['status'] = 'ready'
    batch['scanned_at'] = now_iso()
    _set_progress(batch, 'ready', len(out_groups), len(out_groups),
                  f'去重完成：{len(items)} 个文件 → {len(out_groups)} 段唯一音频')
    store.log(bid, f'扫描完成：{len(files)} 个文件，可读 {len(items)}，唯一内容 {len(out_groups)}')
    store.save(batch)
    return True


def _all_groups(batch: dict[str, Any]) -> list[dict[str, Any]]:
    return batch.get('groups') or []


def _dup_links(grp: dict[str, Any]) -> list[dict[str, Any]]:
    """Map dedupe links to member rels, tolerating out-of-range/legacy indices."""
    members = grp.get('members') or []
    out: list[dict[str, Any]] = []
    for l in grp.get('links') or []:
        mi = l.get('member')
        if not isinstance(mi, int) or not (0 <= mi < len(members)):
            continue
        out.append({'rel': members[mi].get('rel'), 'similarity': l.get('similarity'),
                    'kind': l.get('kind')})
    return out


def _mark_group_failed(g: dict[str, Any], message: str) -> None:
    g['status'] = 'failed'
    g['error'] = message[:2000]
    g.setdefault('errors', []).append(message[:2000])


def _asr_file(gd: Path, engine: str) -> Path:
    """Resolve this group's ASR result file for an engine id.  Prefers the exact
    ``asr_<engine>.json``; if only a legacy file written under a different id hash
    exists (same prefix__slug), reuse it so a path/id change never re-runs ASR."""
    p = gd / f'asr_{engine}.json'
    if p.exists():
        return p
    pref = asr_models._engine_prefix(engine)
    try:
        cands = [f for f in gd.glob('asr_*.json')
                 if asr_models._engine_prefix(f.name[4:-5]) == pref]
    except Exception:
        cands = []
    return cands[0] if len(cands) == 1 else p


def _consume_summary_skips(groups: list[dict[str, Any]]) -> int:
    """Apply the per-group one-shot 'skip summary this run' flag (set from the
    left audio list) and clear it so it only affects this run.  Returns how many
    groups were skipped."""
    n = 0
    for g in groups:
        if not g.get('skip_summary'):
            continue
        g.setdefault('stages', {})['summary'] = 'skipped'
        g.pop('skip_summary', None)
        if g.get('status') == 'failed':
            g['status'] = 'pending'
            g['error'] = None
        n += 1
    return n


def _process_batch(bid: str) -> None:
    batch = store.get(bid)
    if batch is None:
        return
    settings = config.load_settings()
    options = config.get_batch_options(batch, settings)
    batch['options'] = options
    ffmpeg = settings.get('ffmpeg_path') or ''
    with _guard:
        _ev = _cancel_events.get(bid)
        _early_cancel = bool(_ev is not None and _ev.is_set())
    # A fresh run (including "继续处理" after a manual ended/stop state) starts
    # without the old manual_ended flag; an early Stop/End requested before this
    # thread actually started is preserved instead of being cleared.
    if not _early_cancel:
        batch['manual_ended'] = False
    batch['status'] = 'processing'
    batch['error'] = None
    batch['notice'] = None
    store.save(batch)
    store.log(bid, '=== 开始处理 ===')
    groups = _all_groups(batch)
    if not groups:
        batch['status'] = 'failed'
        batch['error'] = '这个批次没有可处理的音频组。'
        store.save(batch)
        return

    valid_engine_ids = set(asr_models.engine_ids(settings))

    def _res(e):
        if not e:
            return None
        r = asr_models.resolve_engine(e, settings)
        return r if r in valid_engine_ids else None

    available: list[str] = []
    for e in (settings.get('asr_engines') or []):
        r = _res(e)
        if r and r not in available:
            available.append(r)
    if not available:
        batch['status'] = 'failed'
        batch['error'] = '没有启用任何 ASR 引擎。'
        store.save(batch)
        return
    primary = _res(settings.get('primary_engine')) or available[0]
    sec_choice = _res(settings.get('secondary_engine') or '') or ''
    if sec_choice and sec_choice == primary:
        batch['status'] = 'failed'
        batch['error'] = '主 ASR 和校验 ASR 选了同一个引擎。请到设置里分别选择两个不同的 ASR 引擎。'
        store.save(batch)
        return
    if sec_choice in available:
        secondary = sec_choice
    else:
        secondary = next((e for e in available if e != primary), None)
    opts = options
    asr_count = int(opts.get('asr_count') or 2)
    if asr_count == 2 and secondary is None:
        batch['status'] = 'failed'
        batch['error'] = '本批次选择了“2 次 ASR”，但设置里只启用了 1 个 ASR 引擎。请到设置里启用第二个引擎，或把 ASR 次数改为 1。'
        store.save(batch)
        return
    compare = bool(opts.get('asr_compare')) and asr_count == 2 and secondary is not None
    opts['asr_compare'] = compare
    engines = [primary] + ([secondary] if asr_count == 2 and secondary else [])
    # A translate-only model (ChickenRice v2 CT2) emits Chinese directly and has no
    # source-language transcript.  Comparing its Chinese text against a normal
    # Japanese ASR transcript would mark every cue as a conflict, so in that case
    # we skip raw-text consensus and compare at the translation level instead
    # (the dedicated proofreading cards below).
    raw_compare = compare
    direct_engines = [e for e in engines if asr_models.is_translate_only(e, settings)]
    normal_engines = [e for e in engines if e not in direct_engines]
    original_source_engine = primary
    mixed_language_compare = bool(raw_compare and direct_engines)
    if mixed_language_compare:
        compare = False
        if primary in direct_engines and normal_engines:
            original_source_engine = normal_engines[0]
        _direct_names = '、'.join(asr_models.label_for(e, settings) for e in direct_engines)
        _src_name = asr_models.label_for(original_source_engine, settings)
        if normal_engines:
            _msg = (f'检测到直译模型（{_direct_names}）只输出中文、不生成原文：不做原文级双 ASR 冲突比对'
                    f'（否则会把日文原文与中文直译全部误判为“冲突/待检验”）。原文采用 {_src_name} 的原文字幕；'
                    f'{_direct_names} 的输出作为翻译候选，在“字幕校对 · 原文 / 翻译卡片”里与翻译译文并排对照。')
        else:
            _msg = f'检测到直译模型（{_direct_names}）不生成原文：跳过原文级双 ASR 冲突比对；原文采用 {_src_name}。'
        if primary in direct_engines and normal_engines:
            _msg += f'（原主 ASR 选的是不输出原文的直译模型，已改用 {_src_name} 作为原文字幕来源）'
        store.log(bid, _msg)
        batch['notice'] = _msg
        batch['comparison_mode'] = 'translation_level'
    else:
        batch.pop('comparison_mode', None)

    # Legacy repair: older builds compared raw Japanese V3 text with ChickenRice's
    # Chinese output and flagged every cue as a conflict.  Re-processing such a
    # group clears that consensus + downstream files so they are rebuilt as
    # conflict-free primary original subtitles + translation-level cards.
    _repaired = 0
    for _g in groups:
        if _g.get('status') == 'failed':
            continue
        _gd = store.group_dir(bid, _g['id'])
        _cp = _gd / 'consensus.json'
        if not _cp.exists():
            continue
        try:
            _oldc = json.loads(_cp.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(_oldc, dict) or _oldc.get('comparison_enabled') is False:
            continue
        _pe = str(_oldc.get('primary_engine') or '')
        _se = str(_oldc.get('secondary_engine') or '')
        if not (asr_models.is_translate_only(_se, settings) or asr_models.is_translate_only(_pe, settings)):
            continue
        _st = _g.setdefault('stages', {})
        for _k in ('consensus', 'conflict_translate', 'translate', 'summary', 'chickenrice_compare'):
            _st.pop(_k, None)
        for _fn in ('consensus.json', 'conflicts.json', 'original.srt', 'translated.srt', 'bilingual.srt',
                    'translation.json', 'translation_qa.json', 'translation_compare.json', 'story.json', 'story.md'):
            try:
                (_gd / _fn).unlink(missing_ok=True)
            except Exception:
                pass
        _g['stats'] = {}
        _g['conflict_count'] = 0
        _g['agreement_rate'] = None
        _g['title'] = None
        _g['status'] = 'pending'
        _g['error'] = None
        _repaired += 1
    if _repaired:
        store.log(bid, f'检测到旧版混合语言原文对比结果 {_repaired} 组：将重建为无冲突的原文 + 翻译层校对卡片（重新生成 original.srt / 译文 / 校对卡片）。')
        store.save(batch)
    try:
        pf = vram.preflight(settings, engines)
        for w in pf.get('warnings') or []:
            store.log(bid, '显存提示: ' + w)
        for n in pf.get('notes') or []:
            store.log(bid, '显存说明: ' + n)
        if pf.get('warnings'):
            _w = '显存提醒：' + '；'.join(pf['warnings'])
            batch['notice'] = (str(batch.get('notice')) + '；' + _w) if batch.get('notice') else _w
        batch['vram_check'] = {'gpu': pf.get('gpu'), 'peak_estimate_mb': pf.get('peak_estimate_mb'),
                               'warnings': pf.get('warnings') or []}
    except Exception as e:
        store.log(bid, '显存预检失败: ' + str(e))
    trans_provider = opts.get('translation_provider') or 'deepseek'
    do_summary = bool(opts.get('do_summary', True))
    sum_setting = opts.get('summary_provider') or 'deepseek'
    # Summary always uses its OWN API configuration (purpose='summary'); it is
    # independent from the translation provider. Legacy 'inherit' maps to deepseek.
    summary_provider = sum_setting if sum_setting in ('deepseek', 'custom', 'local') else 'deepseek'

    def _cancel_requested() -> bool:
        _evx = _cancel_events.get(bid)
        return bool(_evx is not None and _evx.is_set())

    def _finish_cancelled() -> None:
        ended = bool(batch.get('manual_ended'))
        msg = ('已手动结束任务。已完成的阶段保留；如需补跑可点“继续处理”。' if ended
               else '已按用户请求停止。已完成的阶段保留；点击“继续处理”可继续。')
        batch['notice'] = msg
        batch['error'] = None
        _finalize_batch_counts(batch)
        batch['status'] = 'ended' if ended else 'partial'
        _set_progress(batch, 'interrupted', 0, 0, msg)
        store.log(bid, msg)
        store.save(batch)

    def _stop_if_cancelled() -> bool:
        if _cancel_requested():
            _finish_cancelled()
            return True
        return False

    if _stop_if_cancelled():
        return

    # A retry after a failed attempt should retry failed groups; completed
    # stages are still skipped below via group['stages'].
    for g in groups:
        if g.get('status') == 'failed':
            g['status'] = 'pending'
            g['error'] = None
            store.save(batch)

    # -------- Stage 1: prepare audio / stereo analysis --------
    # prepared.wav is deleted once a group finishes (it is the biggest per-group
    # artifact).  If a finished group is re-processed later (options changed /
    # legacy repair), regenerate it whenever an ASR engine still needs to run.
    def _needs_prep(g: dict[str, Any]) -> bool:
        if g.get('status') == 'done':
            return False
        st = g.get('stages', {})
        if 'prep' not in st:
            return True
        if (store.group_dir(bid, g['id']) / 'prepared.wav').exists():
            return False
        return any(st.get(f'asr:{e}') != 'done' for e in engines)

    todo = [g for g in groups if _needs_prep(g)]
    for i, g in enumerate(todo, 1):
        if _stop_if_cancelled():
            return
        _set_progress(batch, 'prep', i - 1, len(todo), f'准备音频 {i}/{len(todo)}')
        try:
            gd = store.group_dir(bid, g['id'])
            gd.mkdir(parents=True, exist_ok=True)
            rep = g['representative']
            analysis = analyze_channels(ffmpeg, rep['path'], float(rep['duration']), int(rep.get('channels') or 0))
            g['channel'] = analysis
            prep = prepare_wav(ffmpeg, rep['path'], str(gd / 'prepared.wav'), float(rep['duration']),
                               int(rep.get('channels') or 0), analysis)
            atomic_write_json(gd / 'prep.json', {'analysis': analysis, 'prep': prep, 'rep': rep})
            g.setdefault('stages', {})['prep'] = 'done'
            store.log(bid, f'{g["id"]} {rep["rel"]}: 声道 {analysis.get("kind")} - {analysis.get("advice")}')
            store.save(batch)
        except Exception as e:
            _mark_group_failed(g, f'准备音频失败: {e}')
            store.save(batch)

    if _stop_if_cancelled():
        return

    # -------- Stage 2: ASR engines, one worker per engine --------
    for engine in engines:
        if _stop_if_cancelled():
            return
        jobs: list[dict[str, Any]] = []
        for g in groups:
            st = g.get('stages', {})
            if st.get('prep') != 'done' or st.get(f'asr:{engine}') == 'done':
                continue
            gd = store.group_dir(bid, g['id'])
            out = _asr_file(gd, engine)
            if out.exists() and out.stat().st_size > 10:
                st[f'asr:{engine}'] = 'done'
                continue
            audio = gd / 'prepared.wav'
            if not audio.exists():
                continue
            jobs.append({'id': g['id'], 'audio': str(audio), 'out': str(out)})
        if not jobs:
            continue
        _set_progress(batch, f'asr:{engine}', 0, len(jobs), f'载入 {engine} 模型并识别 {len(jobs)} 段唯一音频…')
        store.log(bid, f'ASR {engine}: {len(jobs)} 个任务')
        by_id = {g['id']: g for g in groups}
        progress_holder = {'done': 0, 'total': len(jobs)}
        fatal_message: dict[str, Any] = {}

        def on_event(ev: dict[str, Any], engine=engine, jobs=jobs, progress_holder=progress_holder) -> None:
            typ = ev.get('event')
            if typ == 'vram_peak':
                vram.record_calibration(engine, str(ev.get('backend') or ''),
                                        str(ev.get('compute_type') or ''), int(ev.get('peak_delta_mb') or 0))
                store.log(bid, f'{engine} 实测显存峰值 {ev.get("peak_delta_mb")} MiB，已用于后续显存预估校准')
            elif typ == 'loaded':
                _dev = (' [' + str(ev.get('device')) + ']') if ev.get('device') else ''
                _mem = ''
                if ev.get('vram_allocated_mb') is not None:
                    _mem = f' · 显存 {ev.get("vram_allocated_mb")} MiB'
                store.log(bid, f'{engine} 模型已载入: {ev.get("model")}{_dev}{_mem}')
                _set_progress(batch, f'asr:{engine}', 0, 100, f'{engine} 模型已载入，开始识别…')
            elif typ == 'job_done':
                g = by_id.get(str(ev.get('id')))
                if g is not None:
                    g.setdefault('stages', {})[f'asr:{engine}'] = 'done'
                    try:
                        r = json.loads((store.group_dir(bid, g['id']) / f'asr_{engine}.json').read_text(encoding='utf-8'))
                        g.setdefault('asr_meta', {})[engine] = {
                            'model': r.get('model'), 'language': r.get('language'),
                            'elapsed': r.get('elapsed'), 'used_aligner': r.get('used_aligner'),
                            'units': len(r.get('segments') or r.get('items') or []),
                        }
                    except Exception:
                        pass
                    progress_holder['done'] += 1
                    _pct = int(round(progress_holder['done'] / max(1, progress_holder['total']) * 100))
                    _set_progress(batch, f'asr:{engine}', _pct, 100,
                                  f'{engine} 已完成 {progress_holder["done"]}/{progress_holder["total"]}')
                    store.log(bid, f'{g["id"]} ASR {engine} 完成')
                    store.save(batch)
            elif typ == 'job_error':
                g = by_id.get(str(ev.get('id')))
                if g is not None:
                    _mark_group_failed(g, f'{engine} 识别失败: {ev.get("error")}')
                    store.save(batch)
                store.log(bid, f'ASR {engine} {ev.get("id")} 失败: {ev.get("error")}')
            elif typ == 'fatal':
                fatal_message['error'] = str(ev.get('error') or 'ASR worker 启动失败')
                store.log(bid, f'ASR {engine} 致命错误: {fatal_message["error"]}')
            elif typ == 'complete':
                store.log(bid, f'ASR {engine} 完成')
            else:
                store.log(bid, f'ASR {engine} event: {str(ev)[:500]}')

        # Long Whisper/Qwen runs print tqdm progress (e.g. "[whisper]  24%|...").
        # Surface that percentage in batch.progress so the UI does not look frozen
        # at 0/1 for many minutes.  Writes are throttled (~1s) to keep disk I/O low.
        _prog_state = {'pct': -1, 'at': 0.0}

        def _worker_log(m: str, engine: str = engine, progress_holder=progress_holder, _prog_state=_prog_state) -> None:
            store.log(bid, m)
            try:
                mm = re.search(r'(\d{1,3})%\|', m or '')
                if not mm:
                    return
                pct = max(0, min(100, int(mm.group(1))))
                now = time.time()
                if pct == _prog_state['pct']:
                    return
                if pct < 100 and (now - _prog_state['at']) < 1.0:
                    return
                _prog_state['pct'] = pct
                _prog_state['at'] = now
                total_jobs = max(1, int(progress_holder['total'] or 1))
                base = int(progress_holder['done'] or 0)
                overall = int(round((base + pct / 100.0) / total_jobs * 100))
                overall = max(0, min(100, overall))
                _set_progress(batch, f'asr:{engine}', overall, 100,
                              f'{engine} 识别中… {overall}%（第 {base + 1}/{total_jobs} 个任务 {pct}%）')
            except Exception:
                pass

        rc = run_engine(bid, engine, jobs, settings, store.batch_dir(bid) / 'manifests',
                        on_event=on_event, log=_worker_log,
                        cancel_event=_cancel_events.get(bid))
        if rc in (-8, -9):
            # Worker was killed (user stop / stall watchdog).  Mark unfinished
            # groups failed-free but stop the whole batch so nothing runs on.
            for j in jobs:
                g = by_id.get(j['id'])
                if g is not None and g.get('stages', {}).get(f'asr:{engine}') != 'done':
                    g['status'] = 'pending'
            if rc == -9:
                if batch.get('manual_ended'):
                    _msg = '已手动结束任务。已完成的阶段保留；如需补跑可点“继续处理”。'
                    _status = 'ended'
                else:
                    _msg = '已按用户请求停止。已完成的阶段保留；点击“继续处理”可继续。'
                    _status = 'partial'
            else:
                _msg = f'{engine} 识别长时间无响应，已自动终止。点击“继续处理”可重试。'
                _status = 'partial'
            batch['notice'] = _msg
            batch['error'] = None
            _finalize_batch_counts(batch)
            batch['status'] = 'ended' if batch.get('manual_ended') else _status
            _set_progress(batch, 'interrupted', 0, 0, _msg)
            store.log(bid, _msg)
            store.save(batch)
            return
        for j in jobs:
            g = by_id.get(j['id'])
            if g is None:
                continue
            out = Path(j['out'])
            if out.exists() and out.stat().st_size > 10:
                if g.setdefault('stages', {}).get(f'asr:{engine}') != 'done':
                    g['stages'][f'asr:{engine}'] = 'done'
            else:
                if g.get('status') != 'failed':
                    detail = fatal_message.get('error') or f'ASR worker 退出码 {rc}，未生成结果'
                    _mark_group_failed(g, f'{engine} 识别失败: {detail}')
        if rc != 0 and not fatal_message.get('error'):
            msg = f'{engine} worker 退出码 {rc}'
            batch['error'] = msg
            store.log(bid, msg)
        store.save(batch)
        _set_progress(batch, f'asr:{engine}', 100, 100, f'{engine} 识别完成')

    if _stop_if_cancelled():
        return

    # -------- Stage 3: consensus --------
    for g in groups:
        if _stop_if_cancelled():
            return
        if g.get('status') == 'failed':
            continue
        gd = store.group_dir(bid, g['id'])
        cpath = gd / 'consensus.json'
        if 'consensus' in g.get('stages', {}) and cpath.exists():
            continue
        if not compare:
            # 单次 ASR、用户关闭对比，或包含“只输出中文直译、不生成原文”的模型：
            # 原文直接采用正常 ASR（原文字幕来源）的文本；不产生原文级冲突。
            try:
                src_engine = original_source_engine if mixed_language_compare else primary
                src_path = _asr_file(gd, src_engine)
                if not src_path.exists() and src_engine != primary:
                    src_engine = primary
                    src_path = _asr_file(gd, primary)
                payload = json.loads(src_path.read_text(encoding='utf-8'))
                units = consensus_mod.units_for_engine(payload, src_engine, float(g['representative']['duration']))
                cu = []
                for i, u in enumerate(units, 1):
                    cu.append({'id': f'u{i:04d}', 'start': round(u['start'], 3), 'end': round(u['end'], 3),
                               'kind': 'unverified', 'similarity': None,
                               'primary_text': u['text'], 'secondary_text': '',
                               'final_text': u['text'], 'final_source': 'primary',
                               'reviewed': False, 'needs_review': False})
                c = {'version': 1, 'comparison_enabled': False,
                     'primary_engine': src_engine, 'secondary_engine': None,
                     'available_engines': engines,
                     'thresholds': {}, 'duration': float(g['representative']['duration']),
                     'units': cu, 'stats': {'total': len(cu), 'agree': 0, 'minor': 0, 'conflict': 0,
                                             'secondary_only': 0, 'unresolved': 0, 'agreement_rate': None},
                     'generated_at': now_iso()}
                if mixed_language_compare:
                    c['comparison_disabled_reason'] = 'translate_only_peer'
                    c['direct_translate_engines'] = direct_engines
                    c['original_source_engine'] = src_engine
                    c['translation_compare_pending'] = True
                cpath.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding='utf-8')
                consensus_mod.write_consensus_files(gd, c)
                g.setdefault('stages', {})['consensus'] = 'done'
                g.setdefault('stats', {})['consensus'] = c['stats']
                g['conflict_count'] = 0
                g['agreement_rate'] = None
                if mixed_language_compare:
                    note = f'直译模型（不生成原文）不参与原文级冲突比对；原文采用 {src_engine}'
                else:
                    note = '两次 ASR 已运行但关闭了对比' if (asr_count == 2 and secondary) else '单次 ASR'
                store.log(bid, f'{g["id"]}: {note}，直接使用原文字幕')
                store.save(batch)
            except Exception as e:
                _mark_group_failed(g, f'共识生成失败: {e}')
                store.save(batch)
            continue
        try:
            ppath = gd / f'asr_{primary}.json'
            spath = gd / f'asr_{secondary}.json'
            if not ppath.exists() or not spath.exists():
                raise RuntimeError('缺少其中一个 ASR 的结果文件')
            pp = json.loads(ppath.read_text(encoding='utf-8'))
            sp = json.loads(spath.read_text(encoding='utf-8'))
            c = consensus_mod.build_consensus(
                pp, sp, primary, secondary, float(g['representative']['duration']),
                accept=float(settings.get('consensus_accept') or 0.92),
                minor=float(settings.get('consensus_minor') or 0.72),
                review_threshold=float(settings.get('consensus_review') or 0.5),
            )
            consensus_mod.write_consensus_files(gd, c)
            g.setdefault('stages', {})['consensus'] = 'done'
            g.setdefault('stats', {})['consensus'] = c['stats']
            g['conflict_count'] = int(c['stats'].get('unresolved') or 0)
            g['agreement_rate'] = c['stats'].get('agreement_rate')
            store.log(bid, f'{g["id"]}: 共识 {c["stats"]}')
            store.save(batch)
        except Exception as e:
            _mark_group_failed(g, f'共识生成失败: {e}')
            store.save(batch)

    # recompute conflict counts for all
    for g in groups:
        try:
            cpath = store.group_dir(bid, g['id']) / 'consensus.json'
            if cpath.exists():
                c = json.loads(cpath.read_text(encoding='utf-8'))
                g['conflict_count'] = int(c.get('stats', {}).get('unresolved') or 0)
                g['agreement_rate'] = c.get('stats', {}).get('agreement_rate')
        except Exception:
            pass
    store.save(batch)

    if _stop_if_cancelled():
        return

    # -------- Stage 4: translation --------
    def _pending_translation(g: dict[str, Any]) -> bool:
        return (g.get('status') != 'failed' and 'consensus' in g.get('stages', {})
                and g.get('stages', {}).get('translate') != 'done')

    pending_translation = [g for g in groups if _pending_translation(g)]
    if trans_provider == 'none':
        for g in groups:
            if g.get('status') != 'failed' and 'consensus' in g.get('stages', {}):
                g.setdefault('stages', {})['translate'] = 'skipped'
        store.log(bid, '已按选项跳过翻译。')
        store.save(batch)
    elif pending_translation:
        problem = provider_problem(settings, trans_provider)
        if problem:
            batch['status'] = 'partial'
            batch['notice'] = f'已完成识别与原文字幕；翻译服务 {provider_label(trans_provider)} 未就绪：{problem}。配置后点击“继续处理”。'
            _set_progress(batch, 'needs_key', 0, 0, batch['notice'])
            store.log(bid, batch['notice'])
            store.save(batch)
            _finalize_batch_counts(batch)
            return
        for gi, g in enumerate(groups, 1):
            if _stop_if_cancelled():
                return
            if not _pending_translation(g):
                continue
            gd = store.group_dir(bid, g['id'])
            orig_srt = gd / 'original.srt'
            if not orig_srt.exists():
                _mark_group_failed(g, '缺少 original.srt')
                store.save(batch)
                continue
            try:
                _set_progress(batch, 'translate', gi - 1, len(groups), f'翻译 {gi}/{len(groups)}：{g["representative"]["rel"]}')
                cues = parse_srt(orig_srt.read_text(encoding='utf-8'))

                def _tr_progress(a, b, gi=gi):
                    _set_progress(batch, 'translate', gi - 1, len(groups),
                                  f'翻译 {gi}/{len(groups)}（分批 {a}/{b}）')
                    if _cancel_requested():
                        raise _StopRequested()
                # Text translation only. ChickenRice v2 direct translation is no
                # longer a translation-method option; it is used ONLY as the
                # proofreading comparison candidate in Stage 4c (and as an ASR
                # verification engine, without generating conflicts).
                translated = translate_cues(cues, settings, provider=trans_provider, progress=_tr_progress)
                qa = save_translation_outputs(gd, cues, translated)
                g.setdefault('stages', {})['translate'] = 'done'
                g.setdefault('stats', {})['translation'] = {'total': qa.get('total'), 'flagged': qa.get('flagged'),
                                                             'provider': trans_provider}
                store.save(batch)
                store.log(bid, f'{g["id"]}: 翻译完成（{provider_label(trans_provider)}），QA flagged {qa.get("flagged")}/{qa.get("total")}')
            except _StopRequested:
                _finish_cancelled()
                return
            except Exception as e:
                _mark_group_failed(g, f'翻译失败: {e}')
                store.save(batch)

    if _stop_if_cancelled():
        return

    # -------- Stage 4b: translate both sides of disputed units --------

    def _needs_conflict_translation(c: dict[str, Any]) -> bool:
        for u in c.get('units', []):
            if not u.get('needs_review'):
                continue
            pt = str(u.get('primary_text') or '').strip()
            st = str(u.get('secondary_text') or '').strip()
            if pt and not str(u.get('primary_text_zh') or '').strip():
                return True
            if st and not str(u.get('secondary_text_zh') or '').strip():
                return True
        return False

    if compare and trans_provider != 'none':
        for gi, g in enumerate(groups, 1):
            if _stop_if_cancelled():
                return
            if g.get('status') == 'failed' or 'consensus' not in g.get('stages', {}):
                continue
            gd = store.group_dir(bid, g['id'])
            cpath = gd / 'consensus.json'
            try:
                c = json.loads(cpath.read_text(encoding='utf-8'))
                if not _needs_conflict_translation(c):
                    continue
                _set_progress(batch, 'conflict_translate', gi - 1, len(groups),
                              f'翻译冲突候选 {gi}/{len(groups)}：{g["representative"]["rel"]}')
                info = translate_conflict_choices(c, settings, provider=trans_provider)
                consensus_mod.write_consensus_files(gd, c)
                g.setdefault('stages', {})['conflict_translate'] = 'done'
                store.log(bid, f'{g["id"]}: 冲突候选对照译文完成（{info.get("units")} 段 / {info.get("texts")} 条）')
                store.save(batch)
            except Exception as e:
                _mark_group_failed(g, f'冲突候选翻译失败: {e}')
                store.save(batch)

    if _stop_if_cancelled():
        return

    # -------- Stage 4c: translation-level proofreading (ChickenRice v2 direct) --------
    # When the normal text translation used an LLM provider, also show the
    # ChickenRice direct Chinese output next to the ASR original + its text
    # translation in the two-sided "字幕校对" cards.  If a translate-only
    # ChickenRice model already ran as one of the ASR engines, reuse its output
    # instead of loading the model a second time.
    cr_compare_model = asr_models.chickenrice_model(settings)
    compare_wanted = (bool(settings.get('chickenrice_compare', True))
                      and trans_provider in ('deepseek', 'custom', 'local'))
    do_cr_compare = compare_wanted and (cr_compare_model is not None or bool(direct_engines))
    if compare_wanted and not do_cr_compare:
        store.log(bid, '海南鸡饭 v2 直译对比已开启，但没有发现海南鸡饭 v2 模型，跳过翻译层对比。')
    if do_cr_compare:
        cmp_threshold = float(settings.get('translation_compare_threshold') or 0.5)
        for gi, g in enumerate(groups, 1):
            if _stop_if_cancelled():
                return
            if g.get('status') == 'failed' or 'consensus' not in g.get('stages', {}):
                continue
            if g.get('stages', {}).get('translate') != 'done':
                continue
            if g.get('stages', {}).get('chickenrice_compare') == 'done':
                continue
            gd = store.group_dir(bid, g['id'])
            try:
                _set_progress(batch, 'chickenrice_compare', gi - 1, len(groups),
                              f'字幕校对 · 原文/翻译卡片 {gi}/{len(groups)}：{g["representative"]["rel"]}')
                orig_cues = parse_srt((gd / 'original.srt').read_text(encoding='utf-8'))
                tr_items = json.loads((gd / 'translation.json').read_text(encoding='utf-8')).get('items', [])
                if len(tr_items) != len(orig_cues):
                    # Fall back to parsing translated.srt if translation.json is older.
                    tr_items = parse_srt((gd / 'translated.srt').read_text(encoding='utf-8'))
                orig_engine = ''
                try:
                    cdata = json.loads((gd / 'consensus.json').read_text(encoding='utf-8'))
                    orig_engine = str(cdata.get('primary_engine') or '')
                except Exception:
                    orig_engine = ''
                orig_label = asr_models.label_for(orig_engine, settings) if orig_engine else ''
                # Prefer the ChickenRice ASR result already generated in Stage 2.
                direct = None
                direct_model_label = ''
                for _de in direct_engines:
                    _dp = _asr_file(gd, _de)
                    if g.get('stages', {}).get(f'asr:{_de}') == 'done' and _dp.exists():
                        _raw = json.loads(_dp.read_text(encoding='utf-8'))
                        _segs = _raw.get('segments') or []
                        direct = chickenrice_translate.align_translation_segments(orig_cues, _segs)
                        direct_model_label = asr_models.label_for(_de, settings)
                        store.log(bid, f'{g["id"]}: 字幕校对使用已生成的 {direct_model_label} 输出（{len(_segs)} 段，不再重复加载模型）')
                        break
                if direct is None:
                    _audio = gd / 'prepared.wav'
                    if not _audio.exists():
                        _audio = Path(g['representative'].get('path') or '')
                    direct = chickenrice_translate.translate_cues(
                        orig_cues, settings, str(_audio),
                        progress=lambda a, b, gi=gi: _set_progress(
                            batch, 'chickenrice_compare', gi - 1, len(groups),
                            f'字幕校对 · 原文/翻译卡片 {gi}/{len(groups)}'),
                        log=lambda m, gi=gi: store.log(bid, f'{g["id"]} {m}'))
                    direct_model_label = str((cr_compare_model or {}).get('label') or (cr_compare_model or {}).get('id') or '海南鸡饭 v2 · 直译')
                cmp_payload = chickenrice_translate.build_translation_compare(
                    orig_cues, tr_items, direct,
                    translated_provider=provider_label(trans_provider),
                    original_engine=orig_engine, original_label=orig_label,
                    direct_model=direct_model_label,
                    threshold=cmp_threshold)
                chickenrice_translate.save_translation_compare(gd, cmp_payload)
                g.setdefault('stages', {})['chickenrice_compare'] = 'done'
                store.save(batch)
                st = cmp_payload.get('stats', {})
                store.log(bid, f'{g["id"]}: 字幕校对卡片已生成（{st.get("total", 0)} 条；原文+翻译 / {direct_model_label}）')
            except Exception as e:
                store.log(bid, f'{g["id"]}: 字幕校对（海南鸡饭 v2 直译）失败（不影响字幕结果）: {e}')
                store.save(batch)

    if _stop_if_cancelled():
        return

    # -------- Stage 5: summary --------
    _n_summary_skipped = _consume_summary_skips(groups)
    if _n_summary_skipped:
        store.log(bid, f'本次跳过故事总结：{_n_summary_skipped} 篇（用户勾选）')
        store.save(batch)

    def _pending_summary(g: dict[str, Any]) -> bool:
        if g.get('status') == 'failed' or 'consensus' not in g.get('stages', {}):
            return False
        if g.get('stages', {}).get('summary') in ('done', 'skipped'):
            return False
        if trans_provider != 'none' and g.get('stages', {}).get('translate') != 'done':
            return False
        return True

    pending_summary = [g for g in groups if _pending_summary(g)]
    if not do_summary:
        for g in groups:
            if g.get('status') != 'failed' and 'consensus' in g.get('stages', {}):
                g.setdefault('stages', {})['summary'] = 'skipped'
        store.log(bid, '已按选项跳过故事总结。')
        store.save(batch)
    elif pending_summary:
        problem = provider_problem(settings, summary_provider, purpose='summary')
        if problem:
            batch['status'] = 'partial'
            batch['notice'] = '已完成原文字幕与翻译；总结服务 ' + provider_label(summary_provider) + f'（总结 API）未就绪：{problem}。请到 设置 → ③ 总结 里填写总结 API 配置后点击“继续处理”。'
            _set_progress(batch, 'needs_key', 0, 0, batch['notice'])
            store.log(bid, batch['notice'])
            store.save(batch)
            _finalize_batch_counts(batch)
            return
        for gi, g in enumerate(groups, 1):
            if _stop_if_cancelled():
                return
            if not _pending_summary(g):
                continue
            gd = store.group_dir(bid, g['id'])
            try:
                _set_progress(batch, 'summary', gi - 1, len(groups), f'故事总结 {gi}/{len(groups)}：{g["representative"]["rel"]}')
                trans_srt = gd / 'translated.srt'
                src_srt = trans_srt if (trans_provider != 'none' and trans_srt.exists()) else gd / 'original.srt'
                cues = parse_srt(src_srt.read_text(encoding='utf-8'))
                label = 'translated' if src_srt == trans_srt else 'original'
                result = summarize_cues(cues, settings, echo=lambda m: store.log(bid, f'{g["id"]} {m}'),
                                        source_label=label, provider=summary_provider)
                save_story(gd, result, fallback_title=g['representative']['rel'])
                g.setdefault('stages', {})['summary'] = 'done'
                g['title'] = result['story'].get('title')
                store.save(batch)
                store.log(bid, f'{g["id"]}: 总结完成（{provider_label(summary_provider)}）')
            except Exception as e:
                _mark_group_failed(g, f'故事总结失败: {e}')
                store.save(batch)

    if _stop_if_cancelled():
        return

    # -------- final status --------
    for g in groups:
        if g.get('status') == 'failed':
            continue
        needed = ['prep', 'consensus'] + [f'asr:{e}' for e in engines]
        if trans_provider != 'none':
            needed.append('translate')
        if do_summary:
            needed.append('summary')
        _st = g.get('stages', {})
        _ok = True
        for k in needed:
            v = _st.get(k)
            if v == 'done' or (k == 'summary' and v == 'skipped'):
                continue
            _ok = False
            break
        if _ok:
            g['status'] = 'done'
        elif g.get('status') != 'failed':
            g['status'] = 'pending'
    _finalize_batch_counts(batch)
    _export_and_cleanup_finished(batch)
    _set_progress(batch, 'ended' if batch.get('manual_ended') else ('done' if batch['stats']['failed'] == 0 else 'partial'),
                  batch['stats']['done'], len(groups),
                  f'完成 {batch["stats"]["done"]}/{len(groups)} 段唯一音频')
    store.save(batch)


def _finalize_batch_counts(batch: dict[str, Any]) -> None:
    groups = _all_groups(batch)
    done = sum(1 for g in groups if g.get('status') == 'done')
    failed = sum(1 for g in groups if g.get('status') == 'failed')
    batch['stats']['done'] = done
    batch['stats']['failed'] = failed
    batch['stats']['conflicts'] = sum(int(g.get('conflict_count') or 0) for g in groups)
    if batch.get('manual_ended'):
        batch['status'] = 'ended'
    elif failed == 0 and done == len(groups):
        batch['status'] = 'done'
    elif failed:
        batch['status'] = 'partial'


def _export_and_cleanup_finished(batch: dict[str, Any]) -> None:
    """Copy final subtitles next to the source audio for every finished group, then
    drop the group's big temporary audio (prepared.wav) and leftover chunk
    checkpoints.  Kept OUT of _finalize_batch_counts (which also runs on the cancel
    and needs-key paths) so this heavy disk work happens only on normal completion.
    Conflict playback reads the ORIGINAL audio, not prepared.wav, so deleting it is
    safe; both are regenerated automatically if the group is re-processed."""
    for g in _all_groups(batch):
        if g.get('status') != 'done':
            continue
        gd = store.group_dir(batch['id'], g['id'])
        try:
            rec = export_group_subtitles(gd, batch, g)
            if rec.get('files'):
                store.log(batch['id'], f'{g["id"]}: 字幕已保存到音频文件夹（{len(rec["files"])} 个文件）')
            elif rec.get('errors'):
                store.log(batch['id'], f'{g["id"]}: 保存到音频文件夹失败: {rec["errors"][0]}')
        except Exception as e:
            store.log(batch['id'], f'{g["id"]}: 保存到音频文件夹失败: {e}')
        try:
            (gd / 'prepared.wav').unlink(missing_ok=True)
            for p in gd.glob('*.parts.json'):
                p.unlink(missing_ok=True)
        except Exception:
            pass
