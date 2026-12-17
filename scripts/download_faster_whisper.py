#!/usr/bin/env python
"""Download a faster-whisper (CTranslate2) model into models/, ModelScope-first.

Usage: python scripts/download_faster_whisper.py [repo] [dest_dirname] [source]
  source: ms (ModelScope, default, fast in CN) | hf (Hugging Face) | hfmirror
Resumable (curl -C -) and size-verified; safe to re-run.
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = sys.argv[1] if len(sys.argv) > 1 else 'Systran/faster-whisper-large-v3'
DEST_NAME = sys.argv[2] if len(sys.argv) > 2 else 'faster-whisper-large-v3'
SOURCE = sys.argv[3] if len(sys.argv) > 3 else 'ms'
ROOT = Path(__file__).resolve().parent.parent / 'models' / DEST_NAME
WANT = {'config.json', 'model.bin', 'preprocessor_config.json', 'tokenizer.json', 'vocabulary.json', 'vocabulary.txt'}


def list_ms():
    u = f'https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Root='
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode('utf-8'))
    return [(f['Name'], int(f.get('Size') or 0)) for f in d['Data']['Files'] if f.get('Name')]


def list_hf(host):
    u = f'https://{host}/api/models/{REPO}/tree/main?recursive=true'
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode('utf-8'))
    return [(x['path'], int(x.get('size') or 0)) for x in d if x.get('type') == 'file']


def resolve_url(name):
    if SOURCE == 'ms':
        return f'https://modelscope.cn/models/{REPO}/resolve/master/{name}'
    host = 'huggingface.co' if SOURCE == 'hf' else 'hf-mirror.com'
    return f'https://{host}/{REPO}/resolve/main/{name}'


def main() -> int:
    try:
        files = list_ms() if SOURCE == 'ms' else list_hf('huggingface.co' if SOURCE == 'hf' else 'hf-mirror.com')
    except Exception as e:
        print('LIST FAIL', SOURCE, repr(e), flush=True)
        return 3
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, size in files:
        if name not in WANT:
            continue
        dest = ROOT / name
        if dest.exists() and dest.stat().st_size == size:
            print('SKIP', name, size, flush=True)
            continue
        print('GET', name, size, flush=True)
        cp = subprocess.run(['curl.exe', '-sS', '-L', '--fail', '--retry', '6', '--retry-delay', '3',
                             '-C', '-', '--max-time', '3600', '--no-progress-meter', '-o', str(dest), resolve_url(name)])
        if cp.returncode != 0:
            print('FAIL', name, cp.returncode, flush=True)
            return 1
        got = dest.stat().st_size if dest.exists() else -1
        print('OK', name, got, flush=True)
        if got != size:
            print('SIZE MISMATCH', name, got, size, flush=True)
            return 2
    print('ALL DOWNLOAD DONE', ROOT, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
