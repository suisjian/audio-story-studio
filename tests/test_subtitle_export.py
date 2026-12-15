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
            batch = {'source': str(base), 'kind': 'path'}
            g = {'id': 'g001', 'members': [{'rel': '音声/01.プロローグ.wav'}, {'rel': 'other/02.wav'}],
                 'representative': {'rel': '音声/01.プロローグ.wav', 'path': str(a1)}}
            rec = export_group_subtitles(gd, batch, g)
            self.assertEqual(len(rec['files']), 6)
            self.assertEqual((a1.parent / '01.プロローグ.original.srt').read_text(encoding='utf-8'), 'ORIG')
            self.assertEqual((a1.parent / '01.プロローグ.zh.srt').read_text(encoding='utf-8'), 'ZH')
            self.assertEqual((a1.parent / '01.プロローグ.bilingual.srt').read_text(encoding='utf-8'), 'BI')
            self.assertEqual((a2.parent / '02.zh.srt').read_text(encoding='utf-8'), 'ZH')
            self.assertEqual(g['exported_subtitles']['files'], rec['files'])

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
