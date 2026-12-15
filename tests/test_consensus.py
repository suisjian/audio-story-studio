import json
import tempfile
import unittest
from pathlib import Path

from app.consensus import (build_consensus, resolve_unit, srt_cues_from_consensus,
                           write_consensus_files, public_conflicts)


def qwen_payload(items):
    return {'backend': 'qwen3', 'text': ''.join(it['text'] for it in items), 'items': items}


def whisper_payload(segments):
    return {'backend': 'whisper', 'segments': segments}


class ConsensusTests(unittest.TestCase):
    def test_agree_and_conflict(self):
        q = qwen_payload([
            {'text': 'おはようございます。', 'start': 0.0, 'end': 2.0},
            {'text': '今日はいい天気ですね。', 'start': 2.0, 'end': 4.0},
        ])
        w = whisper_payload([
            {'start': 0.0, 'end': 2.0, 'text': 'おはようございます。', 'avg_logprob': -0.2},
            {'start': 2.0, 'end': 4.0, 'text': '今日は悪い天気ですね。', 'avg_logprob': -0.3},
        ])
        c = build_consensus(q, w, 'qwen3', 'whisper', 4.0, accept=0.92, minor=0.72)
        st = c['stats']
        self.assertEqual(st['total'], 2)
        self.assertGreaterEqual(st['agree'], 1)
        self.assertEqual(st['conflict'] + st['minor'], 1)
        self.assertEqual(len(public_conflicts(c)), 1)
        # primary anchor text is used by default
        cues = srt_cues_from_consensus(c)
        self.assertEqual(len(cues), 2)
        conflict = public_conflicts(c)[0]
        resolve_unit(c, conflict['id'], 'secondary')
        self.assertEqual(c['units'][1]['final_text'], '今日は悪い天気ですね。')
        self.assertEqual(c['stats']['unresolved'], 0)

    def test_write_files_roundtrip(self):
        q = qwen_payload([{'text': 'こんにちは。', 'start': 0.0, 'end': 1.0}])
        w = whisper_payload([{'start': 0.0, 'end': 1.0, 'text': 'こんにちは。'}])
        c = build_consensus(q, w, 'qwen3', 'whisper', 1.0)
        with tempfile.TemporaryDirectory() as d:
            write_consensus_files(d, c)
            self.assertTrue((Path(d) / 'original.srt').exists())
            self.assertTrue((Path(d) / 'conflicts.json').exists())
            self.assertEqual(json.loads((Path(d) / 'conflicts.json').read_text(encoding='utf-8'))['conflicts'], [])


if __name__ == '__main__':
    unittest.main()
