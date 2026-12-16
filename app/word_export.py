from __future__ import annotations

"""Generate a Word document from an ASR result (Qwen3-ASR or Whisper)."""

import io
import re
from datetime import datetime
from typing import Any


def _split_paragraphs(text: str, limit: int = 800) -> list[str]:
    text = str(text or '').strip()
    if not text:
        return ['（没有识别文本）']
    parts = [p.strip() for p in re.split(r'(?<=[。！？!?])', text) if p.strip()]
    out: list[str] = []
    for p in parts:
        while len(p) > limit:
            out.append(p[:limit])
            p = p[limit:]
        if p:
            out.append(p)
    return out or [text]


def _clock(sec: float) -> str:
    sec = max(0.0, float(sec or 0.0))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    if h:
        return f'{h:02d}:{m:02d}:{s:02d}'
    return f'{m:02d}:{s:02d}'


def _asr_title(payload: dict[str, Any], backend: str) -> str:
    model = str(payload.get('model') or '').strip()
    name = re.split(r'[\\/]', model)[-1] if model else ''
    if backend == 'qwen3':
        if name and name.lower() != 'qwen3-asr-1.7b':
            return 'Qwen3-ASR · ' + name + ' 识别结果'
        return 'Qwen3-ASR 1.7B 识别结果'
    if backend == 'whisper':
        if name and name.lower() not in ('large-v3', 'large-v3.pt'):
            return 'Whisper · ' + name.rsplit('.', 1)[0] + ' 识别结果'
        return 'Whisper large-v3 识别结果'
    if backend == 'faster_whisper':
        if name:
            low = name.lower()
            if 'translate' in low and 'zh' in low:
                return '海南鸡 v2 · 日→中直译 识别结果'
            return 'Faster-Whisper · ' + name + ' 识别结果'
        return 'Faster-Whisper 识别结果'
    return 'ASR 识别结果'


def build_asr_docx(payload: dict[str, Any], source_name: str = '') -> bytes:
    """Return a .docx binary for a Qwen3-ASR or Whisper result dict."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    backend = str(payload.get('backend') or 'asr')
    title = _asr_title(payload, backend)
    items = payload.get('items') if backend == 'qwen3' else payload.get('segments')
    items = items or []

    doc = Document()
    doc.core_properties.title = title
    h = doc.add_heading(title, level=0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta = doc.add_paragraph()
    meta.add_run('来源：').bold = True
    meta.add_run(source_name or '（未记录）')
    meta_bits = []
    if backend == 'qwen3':
        meta_bits.append('识别引擎：Qwen3-ASR 1.7B')
        meta_bits.append('时间戳：ForcedAligner' if payload.get('used_aligner') else '时间戳：无')
    elif backend == 'whisper':
        meta_bits.append('识别引擎：Whisper large-v3')
        meta_bits.append('时间戳：word_timestamps')
    elif backend == 'faster_whisper':
        meta_bits.append('识别引擎：Faster-Whisper (CTranslate2)')
        if payload.get('task'):
            meta_bits.append('任务：' + ('translate（直译中文）' if payload.get('task') == 'translate' else 'transcribe'))
        if payload.get('compute_type'):
            meta_bits.append('精度：' + str(payload.get('compute_type')))
        meta_bits.append('时间戳：segment timestamps')
    if payload.get('language'):
        meta_bits.append('语言：' + str(payload.get('language')))
    meta_bits.append('段数：' + str(len(items)))
    if payload.get('elapsed') is not None:
        meta_bits.append('耗时：' + str(payload.get('elapsed')) + ' 秒')
    meta_bits.append('导出：' + datetime.now().strftime('%Y-%m-%d %H:%M'))
    for b in meta_bits:
        doc.add_paragraph(b)

    doc.add_heading('识别全文', level=1)
    for para in _split_paragraphs(str(payload.get('text') or '')):
        doc.add_paragraph(para)

    if items:
        doc.add_heading('带时间戳明细', level=1)
        table = doc.add_table(rows=1, cols=3)
        table.style = 'Table Grid'
        hdr = table.rows[0].cells
        hdr[0].text = '#'
        hdr[1].text = '时间'
        hdr[2].text = '文本'
        for i, it in enumerate(items, 1):
            cells = table.add_row().cells
            cells[0].text = str(i)
            cells[1].text = _clock(it.get('start', 0)) + ' – ' + _clock(it.get('end', 0))
            cells[2].text = str(it.get('text') or '')

    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()
