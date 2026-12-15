#!/usr/bin/env python
"""Download Qwen3-ASR + ForcedAligner with curl from the ModelScope mirror.

Usage: python scripts/download_models.py [--models-dir DIR]
The official HF mirror is slow on some networks; ModelScope is often much faster.
Sizes are read from the ModelScope file listing so an interrupted file is detected.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

REPOS = ['Qwen3-ASR-1.7B', 'Qwen3-ForcedAligner-0.6B']


def list_files(repo: str):
    url = f'https://modelscope.cn/api/v1/models/Qwen/{repo}/repo/files?Revision=master&Root='
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode('utf-8'))
    return data['Data']['Files']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models-dir', default=str(Path(__file__).resolve().parent.parent / 'models'))
    a = ap.parse_args()
    root = Path(a.models_dir)
    for repo in REPOS:
        files = list_files(repo)
        # Skip repo metadata and README; keep small config/tokenizer files.
        wanted = [f for f in files if f.get('Name') and not str(f.get('Name')).startswith('.') and f.get('Name') != 'README.md']
        dst_dir = root / repo
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in wanted:
            name = f['Name']
            size = int(f.get('Size') or 0)
            dest = dst_dir / name
            if dest.exists() and dest.stat().st_size == size:
                print('SKIP', repo, name, size, flush=True)
                continue
            url = f'https://modelscope.cn/models/Qwen/{repo}/resolve/master/{name}'
            print('GET', repo, name, size, flush=True)
            cp = subprocess.run(['curl.exe', '-sS', '-L', '--fail', '--retry', '4', '--retry-delay', '2',
                                 '--max-time', '1500', '--no-progress-meter', '-o', str(dest), url])
            if cp.returncode != 0:
                print('FAIL', repo, name, cp.returncode, flush=True)
                return 1
            got = dest.stat().st_size if dest.exists() else -1
            print('OK', repo, name, got, flush=True)
            if got != size:
                print('SIZE MISMATCH', repo, name, got, size, flush=True)
                return 2
    print('ALL DOWNLOAD DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
