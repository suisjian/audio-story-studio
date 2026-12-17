import json
import tempfile
import unittest
from pathlib import Path

from app.subtitle_export import export_group_subtitles


class SubtitleExportTests(unittest.TestCase):
    def test_export_to_audio_folders(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a1 = base / '音声' / '01.プロローグ.wav'
            a1.parent.mkdir(parents=True)
            a1.write_bytes(b'audio1')
            a2 = base / 'other' / '02.wav'
            a2.parent.mkdir(parents=True)
            a2.write_bytes(b'audio2')
            gd = base / 'group'
            gd.mkdir()
            (gd / 'original.srt').write_text('ORIG', encoding='utf-8')
            (gd / 'translated.srt').write_text('ZH', encoding='utf-8')
            (gd / 'bilingual.srt').write_text('BI', encoding='utf-8')
            (gd / 'asr_whisper.json').write_text(json.dumps({
                'backend': 'whisper',
                'segments': [{'start': 0.0, 'end': 1.5, 'text': 'こんにちは'}],
            }, ensure_ascii=False), encoding='utf-8')
            (gd / 'asr_fw__chickenrice-abc123.json').write_text(json.dumps({
                'backend': 'faster_whisper', 'task': 'translate',
                'segments': [{'start': 0.0, 'end': 1.5, 'text': '你好'}],
            }, ensure_ascii=False), encoding='utf-8')
            batch = {'source': str(base), 'kind': 'path'}
            g = {'id': 'g001', 'members': [{'rel': '音声/01.プロローグ.wav'}, {'rel': 'other/02.wav'}],
                 'representative': {'rel': '音声/01.プロローグ.wav', 'path': str(a1), 'duration': 2.0},
                 'asr_meta': {'whisper': {}, 'fw__chickenrice-abc123': {}}}
            rec = export_group_subtitles(gd, batch, g)
            # 3 final subtitles + ASR1 + ASR2 for each of the two audios.
            self.assertEqual(len(rec['files']), 10)
            self.assertEqual(rec['asr_slots'], [
                {'slot': 'ASR1', 'engine': 'whisper'},
                {'slot': 'ASR2', 'engine': 'fw__chickenrice-abc123'},
            ])
            self.assertEqual((a1.parent / '01.プロローグ.original.srt').read_text(encoding='utf-8'), 'ORIG')
            self.assertEqual((a1.parent / '01.プロローグ.zh.srt').read_text(encoding='utf-8'), 'ZH')
            self.assertEqual((a1.parent / '01.プロローグ.bilingual.srt').read_text(encoding='utf-8'), 'BI')
            asr1 = (a1.parent / '01.プロローグ.ASR1.srt').read_text(encoding='utf-8')
            asr2 = (a1.parent / '01.プロローグ.ASR2.srt').read_text(encoding='utf-8')
            self.assertIn('こんにちは', asr1)
            self.assertIn('00:00:00,000 --> 00:00:01,500', asr1)
            self.assertIn('你好', asr2)
            self.assertNotIn('こんにちは', asr2)
            self.assertEqual((a2.parent / '02.zh.srt').read_text(encoding='utf-8'), 'ZH')
            self.assertTrue((a2.parent / '02.ASR1.srt').is_file())
            self.assertTrue((a2.parent / '02.ASR2.srt').is_file())
            self.assertEqual(g['exported_subtitles']['files'], rec['files'])

    def test_single_asr_exports_only_asr1(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a = base / 'a.wav'
            a.write_bytes(b'x')
            gd = base / 'gd'
            gd.mkdir()
            (gd / 'original.srt').write_text('ORIG', encoding='utf-8')
            (gd / 'asr_qwen3.json').write_text(json.dumps({
                'backend': 'qwen3', 'items': [{'start': 0.0, 'end': 1.0, 'text': 'おはよう'}],
            }, ensure_ascii=False), encoding='utf-8')
            g = {'id': 'g', 'members': [{'rel': 'a.wav'}], 'representative': {'path': str(a), 'duration': 1.0}}
            rec = export_group_subtitles(gd, {'source': str(base)}, g)
            self.assertEqual([s['slot'] for s in rec['asr_slots']], ['ASR1'])
            self.assertTrue((base / 'a.ASR1.srt').is_file())
            self.assertFalse((base / 'a.ASR2.srt').exists())
            self.assertIn('おはよう', (base / 'a.ASR1.srt').read_text(encoding='utf-8'))

    def test_export_no_subtitles_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a = base / 'a.wav'
            a.write_bytes(b'x')
            gd = base / 'gd'; gd.mkdir()
            g = {'id': 'g', 'members': [{'rel': 'a.wav'}], 'representative': {'path': str(a)}}
            rec = export_group_subtitles(gd, {'source': str(base)}, g)
            self.assertEqual(rec['files'], [])


if __name__ == '__main__':
    unittest.main()
