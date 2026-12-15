from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


class LLMError(RuntimeError):
    pass


def chat(settings: dict[str, Any], messages: list[dict[str, str]], *,
         temperature: float | None = None, max_tokens: int = 4096,
         json_mode: bool = True, timeout: int = 180) -> str:
    key = str(settings.get('deepseek_api_key') or '').strip()
    if not key:
        raise LLMError('还没有配置 DeepSeek API Key，请先在设置里填写。')
    base = str(settings.get('deepseek_base_url') or 'https://api.deepseek.com').rstrip('/')
    url = base + '/chat/completions'
    model = str(settings.get('deepseek_model') or 'deepseek-v4-flash')
    body: dict[str, Any] = {
        'model': model,
        'messages': messages,
        'temperature': float(settings.get('deepseek_temperature', 0.2) if temperature is None else temperature),
        'max_tokens': int(max_tokens),
        'stream': False,
    }
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, method='POST', headers={
            'Authorization': 'Bearer ' + key,
            'Content-Type': 'application/json; charset=utf-8',
            'Accept': 'application/json',
            'User-Agent': 'audio-story-studio/0.1',
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode('utf-8', 'replace')
            parsed = json.loads(raw)
            content = parsed['choices'][0]['message'].get('content') or ''
            if not content.strip():
                raise LLMError('DeepSeek 返回了空 content')
            return content
        except urllib.error.HTTPError as e:
            try:
                errbody = e.read().decode('utf-8', 'replace')[:500]
            except Exception:
                errbody = ''
            last_err = LLMError(f'DeepSeek API HTTP {e.code}: {errbody}')
            if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                break
        except Exception as e:
            last_err = e
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise LLMError(str(last_err))


def extract_json(text: str) -> Any:
    s = (text or '').strip()
    if s.startswith(chr(96) * 3):
        s = s.strip(chr(96))
        if '\n' in s:
            first, rest = s.split('\n', 1)
            if first.strip().lower() in ('json', 'json5', ''):
                s = rest
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find('{')
    end = s.rfind('}')
    if start >= 0 and end > start:
        frag = s[start:end + 1]
        try:
            return json.loads(frag)
        except Exception:
            import re
            frag2 = re.sub(r',\s*([}\]])', r'\1', frag)
            try:
                return json.loads(frag2)
            except Exception:
                pass
    raise ValueError('无法从模型输出解析 JSON: ' + (text or '')[:300])
