from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from . import translation_cache
from .llm import LLMError, chat, extract_json, model_name
from .subtitles import make_srt


SYSTEM_TRANSLATE = (
    '你是一名专业的字幕翻译。输入是带编号的原文条目（通常为日语）以及可能附带的语境说明。'
    '请把每一条翻译成自然、口语化的简体中文，用于字幕阅读。\n'
    '要求：\n'
    '1. 严格保持 id 一一对应：不合并、不拆分、不遗漏任何一条。\n'
    '2. 忠实原意和语气，不擅自添加原文没有的情节或解释。\n'
    '3. 人名、专有名词尽量沿用原文汉字；无法确定时可音译并保留原文。\n'
    '4. 只输出 JSON：{"translations":[{"id":1,"text":"译文"}]}。不要输出其它文字。'
)


def _batch_cues(cues: list[dict[str, Any]], max_chars: int = 5000, max_cues: int = 40) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    nchar = 0
    for i, c in enumerate(cues, 1):
        text = str(c.get('text') or '')
        item = {'id': i, 'text': text, 'start': c.get('start', 0), 'end': c.get('end', 0)}
        if cur and (nchar + len(text) > max_chars or len(cur) >= max_cues):
            batches.append(cur)
            cur = []
            nchar = 0
        cur.append(item)
        nchar += len(text) + 8
    if cur:
        batches.append(cur)
    return batches


def _batch_messages(batch: list[dict[str, Any]], glossary: str = '') -> list[dict[str, str]]:
    lines = []
    if glossary.strip():
        lines.append('术语/语境提示（优先遵守，但不要编造原文没有的内容）：' + glossary.strip())
        lines.append('')
    lines.append('待翻译条目：')
    for it in batch:
        lines.append(f"[{it['id']}] {it['text']}")
    return [{'role': 'system', 'content': SYSTEM_TRANSLATE},
            {'role': 'user', 'content': '\n'.join(lines)}]


def _salvage_translations(text: str) -> dict[int, str]:
    """Recover complete {"id":..., "text":...} objects from a truncated JSON reply."""
    out: dict[int, str] = {}
    s = text or ''
    dec = json.JSONDecoder()
    marker = s.find('"translations"')
    start = s.find('[', marker) if marker >= 0 else s.find('[')
    if start < 0:
        return out
    i = start + 1
    while i < len(s):
        while i < len(s) and s[i] in ' \r\n\t,':
            i += 1
        if i >= len(s) or s[i] == ']':
            break
        try:
            obj, j = dec.raw_decode(s, i)
        except Exception:
            break
        if not isinstance(obj, dict):
            break
        try:
            iid = int(obj.get('id'))
        except Exception:
            iid = None
        txt = str(obj.get('text') or '').strip()
        if iid is not None and txt:
            out[iid] = txt
        i = j
    return out


def translate_cues(cues: list[dict[str, Any]], settings: dict[str, Any],
                   progress: Callable[[int, int], None] | None = None,
                   glossary: str = '', provider: str = 'deepseek',
                   max_chars: int | None = None, max_cues: int | None = None) -> list[dict[str, Any]]:
    if not cues:
        return []
    if max_chars is None:
        max_chars = int(settings.get('translate_batch_chars') or 5000)
    if max_cues is None:
        max_cues = int(settings.get('translate_batch_cues') or 40)
    batches = _batch_cues(cues, max_chars, max_cues)
    model = model_name(settings, provider)
    result: dict[int, str] = {}
    for bi, batch in enumerate(batches, 1):
        # Sentence-level cache: sentences already translated (even by an
        # interrupted run) are reused for free; only the rest go to the LLM.
        keys = [translation_cache.make_key(provider, model, it['text'], glossary) for it in batch]
        cached = translation_cache.get_many(keys)
        local: dict[int, str] = {}
        for it, k in zip(batch, keys):
            if k in cached:
                local[it['id']] = cached[k]
        todo = [it for it in batch if it['id'] not in local]
        if todo:
            data = None
            last_out = ''
            for attempt in range(3):
                last_out = chat(settings, _batch_messages(todo, glossary),
                                max_tokens=min(8000, 600 + len(todo) * 160),
                                temperature=0.2 if attempt == 0 else 0.1, provider=provider)
                try:
                    data = extract_json(last_out)
                except Exception:
                    data = None
                if isinstance(data, dict) and isinstance(data.get('translations'), list):
                    break
                data = None
            if data is None:
                salv = _salvage_translations(last_out)
                if salv:
                    data = {'translations': [{'id': k, 'text': v} for k, v in salv.items()]}
            if data is None:
                raise LLMError('翻译返回不是合法 JSON/结构（长度 ' + str(len(last_out)) + '）: ' + last_out[:200])
            for it in data.get('translations'):
                if not isinstance(it, dict):
                    continue
                try:
                    i = int(it.get('id'))
                except Exception:
                    continue
                txt = str(it.get('text') or '').strip()
                if txt:
                    local[i] = txt
            missing = [it for it in todo if it['id'] not in local]
            if missing:
                retry_msg = _batch_messages(missing, glossary)
                retry_msg.append({'role': 'user', 'content': '上次输出漏了这些 id：' + ','.join(str(x['id']) for x in missing) + '。请只返回这些条目的 JSON。'})
                out2 = chat(settings, retry_msg, max_tokens=min(6000, 300 + len(missing) * 120), provider=provider)
                try:
                    data2 = extract_json(out2)
                except Exception:
                    data2 = None
                if isinstance(data2, dict) and isinstance(data2.get('translations'), list):
                    for it in data2.get('translations') or []:
                        try:
                            i = int(it.get('id'))
                        except Exception:
                            continue
                        txt = str(it.get('text') or '').strip()
                        if txt:
                            local[i] = txt
                else:
                    for i, txt in _salvage_translations(out2).items():
                        local[i] = txt
            # Persist whatever DID translate before possibly raising, so a partial
            # batch still saves its cost for the next run instead of re-billing.
            translation_cache.put_many({
                translation_cache.make_key(provider, model, it['text'], glossary): local[it['id']]
                for it in todo if local.get(it['id'])
            })
            still = [it['id'] for it in todo if it['id'] not in local]
            if still:
                raise LLMError(f'翻译缺少这些条目: {still[:20]}')
        result.update(local)
        if progress:
            progress(bi, len(batches))
    translated: list[dict[str, Any]] = []
    for i, c in enumerate(cues, 1):
        translated.append({'start': c.get('start', 0), 'end': c.get('end', 0),
                           'text': result.get(i, ''), 'original': c.get('text', '')})
    return translated


def qa_translations(original_cues: list[dict[str, Any]], translated: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    for i, (a, b) in enumerate(zip(original_cues, translated), 1):
        src = str(a.get('text') or '')
        dst = str(b.get('text') or '')
        if not dst.strip():
            issues.append({'id': i, 'type': 'empty', 'detail': '译文为空'})
            continue
        na = re.findall(r'\d+(?:[.,]\d+)?', src)
        nb = re.findall(r'\d+(?:[.,]\d+)?', dst)
        if sorted(na) != sorted(nb):
            issues.append({'id': i, 'type': 'number', 'detail': f'数字不一致: 原文 {na[:8]} / 译文 {nb[:8]}'})
        if len(src) >= 6 and (len(dst) < len(src) * 0.12 or len(dst) > len(src) * 7):
            issues.append({'id': i, 'type': 'length', 'detail': f'长度比例异常: {len(src)} -> {len(dst)}'})
    return {'total': len(translated), 'flagged': len(issues), 'issues': issues}


def bilingual_srt(original_cues: list[dict[str, Any]], translated: list[dict[str, Any]]) -> str:
    cues = []
    for a, b in zip(original_cues, translated):
        txt = str(b.get('text') or '').strip()
        orig = str(a.get('text') or '').strip()
        if not txt and not orig:
            continue
        cues.append({'start': a.get('start', 0), 'end': a.get('end', 0),
                     'text': (orig + '\n' + txt).strip()})
    return make_srt(cues)


def save_translation_outputs(group_dir: str | Path, original_cues: list[dict[str, Any]],
                              translated: list[dict[str, Any]]) -> dict[str, Any]:
    gd = Path(group_dir)
    (gd / 'translated.srt').write_text(make_srt(translated), encoding='utf-8')
    (gd / 'bilingual.srt').write_text(bilingual_srt(original_cues, translated), encoding='utf-8')
    (gd / 'translation.json').write_text(json.dumps({'items': translated}, ensure_ascii=False, indent=2), encoding='utf-8')
    qa = qa_translations(original_cues, translated)
    (gd / 'translation_qa.json').write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding='utf-8')
    return qa

def translate_conflict_choices(consensus: dict[str, Any], settings: dict[str, Any],
                               provider: str = 'deepseek') -> dict[str, Any]:
    """Translate BOTH candidate texts for every reviewable conflict.

    The user may not read the source language; showing the Chinese meaning of
    each candidate lets them choose without guessing. Results are stored back on
    each consensus unit as primary_text_zh / secondary_text_zh.
    """
    units = consensus.get('units') or []
    todo = [u for u in units if u.get('needs_review') and (str(u.get('primary_text') or '').strip() or str(u.get('secondary_text') or '').strip())]
    if not todo:
        return {'units': 0, 'texts': 0}
    unique: dict[str, int] = {}
    cues: list[dict[str, Any]] = []
    for u in todo:
        for field in ('primary_text', 'secondary_text'):
            txt = str(u.get(field) or '').strip()
            if txt and txt not in unique:
                unique[txt] = len(cues) + 1
                cues.append({'start': float(u.get('start', 0)), 'end': float(u.get('end', 0)), 'text': txt})
    translated = translate_cues(cues, settings, provider=provider, max_chars=2200, max_cues=20)
    by_index: dict[int, str] = {}
    for i, t in enumerate(translated, 1):
        by_index[i] = str(t.get('text') or '').strip()
    zh: dict[str, str] = {}
    for txt, idx in unique.items():
        zh[txt] = by_index.get(idx, '')
    for u in todo:
        pt = str(u.get('primary_text') or '').strip()
        st = str(u.get('secondary_text') or '').strip()
        u['primary_text_zh'] = zh.get(pt, '') if pt else ''
        u['secondary_text_zh'] = zh.get(st, '') if st else ''
    return {'units': len(todo), 'texts': len(cues)}
