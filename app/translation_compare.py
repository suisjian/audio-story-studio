from __future__ import annotations

"""Resolution helpers for the translation-level proofreading cards.

The UI shows, per cue: ASR original + LLM translation (left) vs ChickenRice v2
direct Chinese (right), with a similarity score.  The user picks which text
(or a custom edit) becomes the final subtitle text.  These helpers keep
translation_compare.json / translation.json / translated.srt / bilingual.srt /
translation_qa.json consistent.
"""

import json
from pathlib import Path
from typing import Any


def find_item(compare: dict[str, Any], item_id: Any) -> dict[str, Any] | None:
    try:
        want = int(item_id)
    except (TypeError, ValueError):
        return None
    for it in compare.get('items') or []:
        try:
            if int(it.get('id')) == want:
                return it
        except (TypeError, ValueError):
            continue
    return None


def choose_final_text(item: dict[str, Any], choice: str, custom_text: str | None = None) -> tuple[str, str]:
    """Return (final_text, final_source) for a choice; raise ValueError if invalid."""
    choice = str(choice or '').strip().lower()
    if choice == 'translated':
        text = str(item.get('translated') or '').strip()
        if not text:
            raise ValueError('左侧译文为空，不能采用')
        return text, 'translated'
    if choice == 'chickenrice':
        text = str(item.get('chickenrice') or '').strip()
        if not text:
            raise ValueError('右侧海南鸡饭直译为空白，不能采用')
        return text, 'chickenrice'
    if choice == 'custom':
        text = str(custom_text or '').strip()
        if not text:
            raise ValueError('自定义文本不能为空')
        return text, 'custom'
    if choice in ('drop', 'dropped'):
        return '', 'dropped'
    raise ValueError('choice 必须是 translated / chickenrice / custom / drop')


def set_choice(item: dict[str, Any], choice: str, custom_text: str | None = None) -> str:
    """Apply the choice to the compare item and mark it reviewed."""
    text, src = choose_final_text(item, choice, custom_text)
    item['final_text'] = text
    item['final_source'] = src
    item['reviewed'] = True
    return text


def auto_accept_unreviewed(compare: dict[str, Any]) -> int:
    """Accept the LEFT-hand text (the main ASR's original + its text translation)
    for every item the user has not reviewed.  Returns how many were filled in.
    Items with an empty left translation are left unreviewed."""
    filled = 0
    for it in compare.get('items') or []:
        if it.get('reviewed'):
            continue
        text = str(it.get('translated') or '').strip()
        if not text:
            continue
        it['final_text'] = text
        it['final_source'] = 'translated'
        it['reviewed'] = True
        filled += 1
    if filled:
        refresh_stats(compare)
    return filled


def refresh_stats(compare: dict[str, Any]) -> dict[str, Any]:
    items = compare.get('items') or []
    st = compare.setdefault('stats', {})
    st['reviewed'] = sum(1 for it in items if it.get('reviewed'))
    st['unresolved'] = sum(1 for it in items if it.get('different') and not it.get('reviewed'))
    return st


def write_final_translation(group_dir: str | Path, item_id: Any, final_text: str) -> dict[str, Any]:
    """Write the chosen text into translation.json and regenerate
    translated.srt / bilingual.srt / translation_qa.json."""
    from .translate import save_translation_outputs
    gd = Path(group_dir)
    tp = gd / 'translation.json'
    tr = json.loads(tp.read_text(encoding='utf-8'))
    items = tr.get('items') or []
    try:
        idx = int(item_id) - 1
    except (TypeError, ValueError):
        raise ValueError('无效的字幕序号')
    if not (0 <= idx < len(items)):
        raise ValueError('字幕序号超出范围')
    items[idx]['text'] = final_text
    tr['items'] = items
    orig_cues = [{'start': it.get('start', 0), 'end': it.get('end', 0),
                  'text': str(it.get('original') or '')} for it in items]
    return save_translation_outputs(gd, orig_cues, items)
