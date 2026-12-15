import json
import tempfile
import unittest
from pathlib import Path

from app.consensus import (build_consensus, resolve_unit, srt_cues_from_consensus,
                           write_consensus_files, public_conflicts, apply_review_policy,
                           apply_engine_to_conflicts)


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
            {'start': 2.0, 'end': 4.0, 'text': '全然違う話になりました。', 'avg_logprob': -0.3},
        ])
        c = build_consensus(q, w, 'qwen3', 'whisper', 4.0, accept=0.92, minor=0.72)
        st = c['stats']
        self.assertEqual(st['total'], 2)
        self.assertGreaterEqual(st['agree'], 1)
        self.assertEqual(st['conflict'], 1)
        self.assertEqual(len(public_conflicts(c)), 1)
        # primary anchor text is used by default
        cues = srt_cues_from_consensus(c)
        self.assertEqual(len(cues), 2)
        conflict = public_conflicts(c)[0]
        resolve_unit(c, conflict['id'], 'secondary')
        self.assertEqual(c['units'][1]['final_text'], '全然違う話になりました。')
        self.assertEqual(c['stats']['unresolved'], 0)

    def test_review_policy_auto_accepts_small_differences(self):
        units = [
            {'kind': 'agree', 'similarity': 1.0, 'needs_review': True},
            {'kind': 'minor', 'similarity': 0.85, 'needs_review': True},
            {'kind': 'conflict', 'similarity': 0.8, 'needs_review': True},
            {'kind': 'conflict', 'similarity': 0.3, 'needs_review': True},
            {'kind': 'secondary_only', 'similarity': 0.0, 'needs_review': True},
        ]
        st = apply_review_policy({'units': units, 'stats': {}}, 0.5)
        self.assertEqual([u['needs_review'] for u in units], [False, False, False, True, False])
        self.assertEqual(st['unresolved'], 1)
        self.assertEqual(st['auto_accepted'], 3)
        self.assertEqual(units[1]['auto_resolved'], 'primary')
        self.assertEqual(units[4]['auto_resolved'], 'ignored_secondary_only')

    def test_review_policy_respects_reviewed(self):
        units = [{'kind': 'minor', 'similarity': 0.8, 'needs_review': True, 'reviewed': True},
                 {'kind': 'conflict', 'similarity': 0.2, 'needs_review': True, 'reviewed': False}]
        st = apply_review_policy({'units': units, 'stats': {}}, 0.5)
        self.assertTrue(units[0]['needs_review'])
        self.assertEqual(st['unresolved'], 1)

    def test_review_window_covers_whisper_span(self):
        q = qwen_payload([{'text': 'こんばんは。', 'start': 10.0, 'end': 10.0}])
        w = whisper_payload([{'start': 8.0, 'end': 12.0, 'text': 'おはよう。'}])
        c = build_consensus(q, w, 'qwen3', 'whisper', 20.0)
        u = [x for x in c['units'] if x.get('needs_review')][0]
        self.assertLessEqual(u['review_start'], 8.0)
        self.assertGreaterEqual(u['review_end'], 12.0)
        self.assertGreater(u['review_end'], u['review_start'])

    def test_apply_engine_to_conflicts(self):
        c = {'primary_engine': 'qwen3', 'secondary_engine': 'whisper', 'stats': {}, 'units': [
            {'id': 'u1', 'needs_review': True, 'primary_text': '甲', 'secondary_text': '乙', 'final_text': '甲', 'final_source': 'primary', 'reviewed': False},
            {'id': 'u2', 'needs_review': True, 'primary_text': '', 'secondary_text': '丙', 'final_text': '', 'final_source': '', 'reviewed': False},
            {'id': 'u3', 'needs_review': True, 'primary_text': '丁', 'secondary_text': '戊', 'final_text': '丁', 'final_source': 'primary', 'reviewed': False},
            {'id': 'u4', 'needs_review': False, 'primary_text': '己', 'secondary_text': '庚', 'final_text': '己', 'final_source': 'primary', 'reviewed': False},
        ]}
        self.assertEqual(apply_engine_to_conflicts(c, 'whisper'), 3)
        self.assertEqual([u['final_text'] for u in c['units']], ['乙', '丙', '戊', '己'])
        self.assertTrue(all(not u['needs_review'] for u in c['units'][:3]))
        self.assertEqual(c['stats']['unresolved'], 0)
        self.assertEqual(c['stats']['bulk_applied_engine'], 'whisper')
        with self.assertRaises(ValueError):
            apply_engine_to_conflicts(c, 'nope')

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
