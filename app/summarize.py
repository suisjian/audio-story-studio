from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from .llm import chat, extract_json
from .subtitles import fmt_clock


SYSTEM_MAP = (
    '你是一个音频内容的转写分析助手。你会收到长音频转写文本中的一个片段。'
    '请只依据给出的文字，用简体中文做“事实笔记”，供之后合并成故事总结。\n'
    '要求：\n'
    '1. 不要猜测音频里没有出现的姓名、声优、作品名或情节。\n'
    '2. 如果只是闲聊/教程/杂谈，也如实记下话题，不要硬编故事。\n'
    '3. cues 字段写条目编号范围，例如 "12-18"。\n'
    '输出 JSON：{"events":[{"cues":"1-20","summary":"..."}],"characters":["..."],'
    '"topics":["..."],"quotes":[{"cues":"12","text":"..."}]}'
)

SYSTEM_FINAL = (
    '你是一个音频故事档案的编辑。你会收到分段事实笔记（来自同一段音频的转写）。'
    '请合并、去重，并用简体中文写最终的故事档案。\n'
    '必须只根据提供的笔记，不补充外部知识，不编造人物、声优、作品名或情节。'
    '如果内容不足以构成故事，就把 title 留空、logline 写“这段音频没有明确的故事线”，并在 synopsis 中如实概括话题。\n'
    '输出严格 JSON，字段如下：\n'
    '{\n'
    '  "title": "",\n'
    '  "logline": "一句话梗概，≤60字",\n'
    '  "synopsis": "150-300字左右的故事梗概",\n'
    '  "characters": [{"name":"","role":"","description":""}],\n'
    '  "plot": [{"cues":"1-20","title":"","summary":""}],\n'
    '  "highlights": [{"cues":"12-15","reason":""}],\n'
    '  "tags": [""],\n'
    '  "content_warnings": [""]\n'
    '}\n'
    'cues 必须引用输入里真实存在的条目编号范围；找不到依据的字段用空数组或空字符串。不要输出其它文字。'
)


def _chunk_cues(cues: list[dict[str, Any]], max_chars: int = 5000) -> list[list[tuple[int, dict[str, Any]]]]:
    chunks: list[list[tuple[int, dict[str, Any]]]] = []
    cur: list[tuple[int, dict[str, Any]]] = []
    nchar = 0
    for idx, c in enumerate(cues, 1):
        t = str(c.get('text') or '')
        if cur and (nchar + len(t) > max_chars or len(cur) >= 80):
            chunks.append(cur)
            cur = []
            nchar = 0
        cur.append((idx, c))
        nchar += len(t) + 20
    if cur:
        chunks.append(cur)
    return chunks


def _cue_lines(chunk: list[tuple[int, dict[str, Any]]]) -> str:
    out = []
    for idx, c in chunk:
        out.append(f"[{idx:03d}] {fmt_clock(float(c.get('start', 0)))}-{fmt_clock(float(c.get('end', 0)))} | {c.get('text', '')}")
    return '\n'.join(out)


def _call_map(chunk: list[tuple[int, dict[str, Any]]], settings: dict[str, Any], part: int, total: int,
              provider: str = 'deepseek') -> dict[str, Any]:
    prompt = f'这是第 {part}/{total} 段转写文本：\n' + _cue_lines(chunk)
    out = chat(settings, [{'role': 'system', 'content': SYSTEM_MAP},
                          {'role': 'user', 'content': prompt}],
               max_tokens=3000, provider=provider, purpose='summary')
    try:
        data = extract_json(out)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {'events': [], 'characters': [], 'topics': [], 'quotes': [], 'raw_note': out[:2000]}


def _str_list(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, str) and v.strip():
        return [v.strip()]
    return []


def resolve_cue_ref(ref: Any, n_cues: int) -> tuple[int, int] | None:
    if isinstance(ref, (int, float)):
        i = int(ref)
        return (i, i) if 1 <= i <= n_cues else None
    s = str(ref or '')
    nums = [int(x) for x in re.findall(r'\d+', s)]
    if not nums:
        return None
    a, b = min(nums[0], nums[-1]), max(nums[0], nums[-1])
    if a < 1 or b > n_cues:
        return None
    return a, b


def validate_summary(raw: dict[str, Any], cues: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    n = len(cues)
    warnings: list[str] = []
    out: dict[str, Any] = {
        'title': str(raw.get('title') or '').strip() or None,
        'logline': str(raw.get('logline') or '').strip(),
        'synopsis': str(raw.get('synopsis') or '').strip(),
        'characters': [],
        'plot': [],
        'highlights': [],
        'tags': _str_list(raw.get('tags')),
        'content_warnings': _str_list(raw.get('content_warnings')),
    }
    chars = raw.get('characters') or []
    if isinstance(chars, list):
        for ch in chars:
            if isinstance(ch, dict) and str(ch.get('name') or '').strip():
                out['characters'].append({
                    'name': str(ch.get('name') or '').strip(),
                    'role': str(ch.get('role') or '').strip(),
                    'description': str(ch.get('description') or '').strip(),
                })
            elif isinstance(ch, str) and ch.strip():
                out['characters'].append({'name': ch.strip(), 'role': '', 'description': ''})
    for key in ('plot', 'highlights'):
        for it in raw.get(key) or []:
            if not isinstance(it, dict):
                continue
            span = resolve_cue_ref(it.get('cues') or it.get('cue') or it.get('ids'), n)
            if span is None:
                warnings.append(f'{key}: 丢弃无效的 cues 引用 {it.get("cues")!r}')
                continue
            a, b = span
            item = {'cues': f'{a}' if a == b else f'{a}-{b}',
                    'cue_start': a, 'cue_end': b,
                    'start': float(cues[a - 1].get('start', 0)),
                    'end': float(cues[b - 1].get('end', 0))}
            item['time_label'] = f'{fmt_clock(item["start"])} - {fmt_clock(item["end"])}'
            if key == 'plot':
                item['title'] = str(it.get('title') or '').strip()
                item['summary'] = str(it.get('summary') or '').strip()
            else:
                item['reason'] = str(it.get('reason') or it.get('text') or '').strip()
            out[key].append(item)
    return out, warnings


def render_story_md(story: dict[str, Any], fallback_title: str = '') -> str:
    lines: list[str] = []
    lines.append('# ' + (story.get('title') or fallback_title or '音频故事档案'))
    lines.append('')
    if story.get('logline'):
        lines.append('> ' + str(story['logline']))
        lines.append('')
    lines.append('## 故事梗概')
    lines.append('')
    lines.append(str(story.get('synopsis') or '（无）'))
    lines.append('')
    if story.get('characters'):
        lines.append('## 角色')
        lines.append('')
        for c in story['characters']:
            extra = '，'.join(x for x in (c.get('role'), c.get('description')) if x)
            lines.append(f"- **{c.get('name','')}**" + (f"：{extra}" if extra else ''))
        lines.append('')
    if story.get('plot'):
        lines.append('## 分段时间线')
        lines.append('')
        for it in story['plot']:
            title = it.get('title') or ''
            lines.append(f"- [{it.get('time_label','')}] **{title}** - {it.get('summary','')}")
        lines.append('')
    if story.get('highlights'):
        lines.append('## 亮点')
        lines.append('')
        for it in story['highlights']:
            lines.append(f"- [{it.get('time_label','')}] {it.get('reason','')}")
        lines.append('')
    if story.get('tags'):
        lines.append('## 标签')
        lines.append('')
        lines.append('、'.join(story['tags']))
        lines.append('')
    if story.get('content_warnings'):
        lines.append('## 内容提示')
        lines.append('')
        for w in story['content_warnings']:
            lines.append('- ' + w)
        lines.append('')
    return '\n'.join(lines).strip() + '\n'


def summarize_cues(cues: list[dict[str, Any]], settings: dict[str, Any],
                   echo: Callable[[str], None] | None = None,
                   source_label: str = 'translated',
                   provider: str = 'deepseek') -> dict[str, Any]:
    if not cues:
        raise ValueError('没有字幕文本，无法生成故事总结')
    max_chars = int(settings.get('summary_chunk_chars') or 5000)
    chunks = _chunk_cues(cues, max_chars)
    notes: list[dict[str, Any]] = []
    for i, ch in enumerate(chunks, 1):
        if echo:
            echo(f'总结笔记 {i}/{len(chunks)}')
        note = _call_map(ch, settings, i, len(chunks), provider=provider)
        notes.append({'part': i, 'cue_start': ch[0][0], 'cue_end': ch[-1][0], 'note': note})
    notes_blob = json.dumps({'source_label': source_label, 'notes': notes}, ensure_ascii=False)
    out = chat(settings, [{'role': 'system', 'content': SYSTEM_FINAL},
                          {'role': 'user', 'content': notes_blob}],
               max_tokens=3500, provider=provider, purpose='summary')
    try:
        raw = extract_json(out)
    except Exception:
        raise ValueError('最终总结不是合法 JSON')
    if not isinstance(raw, dict):
        raise ValueError('最终总结不是 JSON 对象')
    story, warnings = validate_summary(raw, cues)
    story['stats'] = {'cues': len(cues), 'chunks': len(chunks), 'source': source_label}
    story['warnings'] = warnings
    return {'story': story,
            'meta': {'cues': len(cues), 'chunks': len(chunks), 'source': source_label,
                     'warnings': warnings}}


def save_story(group_dir: str | Path, result: dict[str, Any], fallback_title: str = '') -> None:
    gd = Path(group_dir)
    (gd / 'story.json').write_text(json.dumps(result['story'], ensure_ascii=False, indent=2), encoding='utf-8')
    (gd / 'story.md').write_text(render_story_md(result['story'], fallback_title), encoding='utf-8')
