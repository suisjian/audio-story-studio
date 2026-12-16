from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


class LLMError(RuntimeError):
    pass


PROVIDER_LABELS = {
    'deepseek': 'DeepSeek API',
    'custom': '第三方中转 API',
    'local': '本地小模型（OpenAI 兼容）',
    'chickenrice': '海南鸡 v2 本地直译',
}


def provider_label(provider: str | None) -> str:
    return PROVIDER_LABELS.get(provider or 'deepseek', str(provider))


def provider_problem(settings: dict[str, Any], provider: str, purpose: str = 'translation') -> str | None:
    """Return a human-readable configuration problem, or None if the provider looks configured.

    purpose='translation' reads the translation API config; purpose='summary'
    reads the independent summary API config (summary_* keys).
    """
    summary = purpose == 'summary'
    prefix = 'summary_' if summary else ''
    whose = '总结的 ' if summary else ''
    if provider == 'deepseek':
        if not str(settings.get(prefix + 'deepseek_api_key') or '').strip():
            return f'未配置{whose}DeepSeek API Key'
        if not str(settings.get(prefix + 'deepseek_base_url') or '').strip():
            return f'未配置{whose}DeepSeek Base URL'
        if not str(settings.get(prefix + 'deepseek_model') or '').strip():
            return f'未配置{whose}DeepSeek 模型名'
        return None
    if provider == 'local':
        if not str(settings.get(prefix + 'local_llm_base_url') or '').strip():
            return f'未配置{whose}本地模型的 Base URL（OpenAI 兼容，如 http://127.0.0.1:11434/v1）'
        if not str(settings.get(prefix + 'local_llm_model') or '').strip():
            return f'未配置{whose}本地模型名（例如 qwen2.5:3b）'
        return None
    if provider == 'custom':
        if not str(settings.get(prefix + 'custom_llm_base_url') or '').strip():
            return f'未配置{whose}第三方中转 API 的 Base URL（OpenAI 兼容，如 https://your-relay.example/v1）'
        if not str(settings.get(prefix + 'custom_llm_model') or '').strip():
            return f'未配置{whose}第三方中转 API 的模型名'
        return None
    if provider == 'chickenrice':
        if summary:
            return '总结不支持海南鸡 v2 本地直译，请在“③ 总结”里选择 DeepSeek API / 第三方中转 API / 本地小模型'
        try:
            from . import asr_models
            if asr_models.chickenrice_model(settings) is None:
                return '未找到海南鸡 v2 本地直译模型（models\\whisper-large-v2-translate-zh-v0.2-st-ct2）'
        except Exception as e:
            return f'海南鸡 v2 模型检测失败: {e}'
        return None
    return f'未知的 LLM 提供方: {provider}'


def _profile(settings: dict[str, Any], provider: str, purpose: str = 'translation') -> dict[str, Any]:
    provider = provider or 'deepseek'
    prefix = 'summary_' if purpose == 'summary' else ''
    if provider == 'deepseek':
        return {
            'name': 'deepseek',
            'base_url': str(settings.get(prefix + 'deepseek_base_url') or 'https://api.deepseek.com').rstrip('/'),
            'api_key': str(settings.get(prefix + 'deepseek_api_key') or '').strip(),
            'model': str(settings.get(prefix + 'deepseek_model') or 'deepseek-v4-flash'),
            'temperature': float(settings.get(prefix + 'deepseek_temperature', 0.2)),
        }
    if provider == 'local':
        return {
            'name': 'local',
            'base_url': str(settings.get(prefix + 'local_llm_base_url') or '').rstrip('/'),
            'api_key': str(settings.get(prefix + 'local_llm_api_key') or '').strip(),
            'model': str(settings.get(prefix + 'local_llm_model') or ''),
            'temperature': float(settings.get(prefix + 'local_llm_temperature', settings.get('deepseek_temperature', 0.2))),
        }
    if provider == 'custom':
        return {
            'name': 'custom',
            'base_url': str(settings.get(prefix + 'custom_llm_base_url') or '').rstrip('/'),
            'api_key': str(settings.get(prefix + 'custom_llm_api_key') or '').strip(),
            'model': str(settings.get(prefix + 'custom_llm_model') or ''),
            'temperature': float(settings.get(prefix + 'custom_llm_temperature', 0.2)),
        }
    raise LLMError('未知的 LLM 提供方: ' + str(provider))


def _post_chat(profile: dict[str, Any], body: dict[str, Any], timeout: int) -> str:
    headers = {
        'Content-Type': 'application/json; charset=utf-8',
        'Accept': 'application/json',
        'User-Agent': 'audio-story-studio/0.1',
    }
    if profile.get('api_key'):
        headers['Authorization'] = 'Bearer ' + profile['api_key']
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(profile['base_url'].rstrip('/') + '/chat/completions', data=data, method='POST', headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode('utf-8', 'replace')
    parsed = json.loads(raw)
    content = (parsed.get('choices') or [{}])[0].get('message', {}).get('content') or ''
    if not content.strip():
        raise LLMError(provider_label(profile['name']) + ' 返回了空 content')
    return content


def chat(settings: dict[str, Any], messages: list[dict[str, str]], *,
         temperature: float | None = None, max_tokens: int = 4096,
         json_mode: bool = True, timeout: int = 180,
         provider: str = 'deepseek', purpose: str = 'translation') -> str:
    profile = _profile(settings, provider, purpose)
    problem = provider_problem(settings, provider, purpose)
    if problem:
        raise LLMError(problem)
    body: dict[str, Any] = {
        'model': profile['model'],
        'messages': messages,
        'temperature': float(profile['temperature'] if temperature is None else temperature),
        'max_tokens': int(max_tokens),
        'stream': False,
    }
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    last_err: Exception | None = None
    use_json_format = bool(json_mode)
    for attempt in range(3):
        if not use_json_format:
            body.pop('response_format', None)
        try:
            return _post_chat(profile, body, timeout)
        except urllib.error.HTTPError as e:
            try:
                errbody = e.read().decode('utf-8', 'replace')[:500]
            except Exception:
                errbody = ''
            last_err = LLMError(f'{provider_label(profile["name"])} HTTP {e.code}: {errbody}')
            # Some OpenAI-compatible local servers don't implement response_format.
            # Retry once without it when the server rejects the request.
            if use_json_format and e.code in (400, 422):
                use_json_format = False
                continue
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
