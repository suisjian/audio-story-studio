import tempfile
import unittest
from pathlib import Path

from app.subtitle_export import ARCHIVE_DIRNAME, export_group_subtitles


class SubtitleExportTests(unittest.TestCase):
    def test_zh_next_to_audio_and_others_in_archive(self):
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
                 'representative': {'rel': '音声/01.プロローグ.wav', 'path': str(a1), 'duration': 2.0}}
            rec = export_group_subtitles(gd, batch, g)
            # 2 Chinese (next to each audio) + 2 archived (original/bilingual) = 4
            self.assertEqual(len(rec['files']), 4)
            self.assertEqual(rec['archive'], str(a1.parent / ARCHIVE_DIRNAME / '01.プロローグ'))
            self.assertEqual((a1.parent / '01.プロローグ.zh.srt').read_text(encoding='utf-8'), 'ZH')
            self.assertEqual((a2.parent / '02.zh.srt').read_text(encoding='utf-8'), 'ZH')
            arch = a1.parent / ARCHIVE_DIRNAME / '01.プロローグ'
            self.assertEqual((arch / 'original.srt').read_text(encoding='utf-8'), 'ORIG')
            self.assertEqual((arch / 'bilingual.srt').read_text(encoding='utf-8'), 'BI')
            # no raw ASR files and no original/bilingual next to the audio
            self.assertFalse((a1.parent / '01.プロローグ.ASR1.srt').exists())
            self.assertFalse((a1.parent / '01.プロローグ.ASR2.srt').exists())
            self.assertFalse((a1.parent / '01.プロローグ.original.srt').exists())
            self.assertFalse((a1.parent / '01.プロローグ.bilingual.srt').exists())
            self.assertEqual(g['exported_subtitles']['files'], rec['files'])

    def test_no_asr_subtitles_generated(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a = base / 'a.wav'
            a.write_bytes(b'x')
            gd = base / 'gd'
            gd.mkdir()
            (gd / 'original.srt').write_text('ORIG', encoding='utf-8')
            (gd / 'translated.srt').write_text('ZH', encoding='utf-8')
            (gd / 'asr_whisper.json').write_text('{"segments":[]}', encoding='utf-8')
            g = {'id': 'g', 'members': [{'rel': 'a.wav'}], 'representative': {'path': str(a), 'duration': 1.0}}
            rec = export_group_subtitles(gd, {'source': str(base)}, g)
            self.assertFalse(any('.ASR1.' in f or '.ASR2.' in f for f in rec['files']))
            self.assertTrue((base / 'a.zh.srt').is_file())
            self.assertTrue((base / ARCHIVE_DIRNAME / 'a' / 'original.srt').is_file())

    def test_export_no_subtitles_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a = base / 'a.wav'
            a.write_bytes(b'x')
            gd = base / 'gd'; gd.mkdir()
            g = {'id': 'g', 'members': [{'rel': 'a.wav'}], 'representative': {'path': str(a)}}
            rec = export_group_subtitles(gd, {'source': str(base)}, g)
            self.assertEqual(rec['files'], [])

    def test_same_name_different_subfolders_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a1 = base / '第一话' / '01.wav'
            a2 = base / '第二话' / '01.wav'
            a1.parent.mkdir(parents=True); a1.write_bytes(b'x')
            a2.parent.mkdir(parents=True); a2.write_bytes(b'y')
            g1 = base / 'g1'; g1.mkdir()
            g2 = base / 'g2'; g2.mkdir()
            (g1 / 'original.srt').write_text('ONE', encoding='utf-8')
            (g1 / 'translated.srt').write_text('Z1', encoding='utf-8')
            (g2 / 'original.srt').write_text('TWO', encoding='utf-8')
            (g2 / 'translated.srt').write_text('Z2', encoding='utf-8')
            batch = {'source': str(base), 'kind': 'path'}
            gr1 = {'id': 'g001', 'members': [{'rel': '第一话/01.wav'}], 'representative': {'rel': '第一话/01.wav', 'path': str(a1), 'duration': 1}}
            gr2 = {'id': 'g002', 'members': [{'rel': '第二话/01.wav'}], 'representative': {'rel': '第二话/01.wav', 'path': str(a2), 'duration': 1}}
            export_group_subtitles(g1, batch, gr1)
            export_group_subtitles(g2, batch, gr2)
            self.assertEqual((a1.parent / ARCHIVE_DIRNAME / '01' / 'original.srt').read_text(encoding='utf-8'), 'ONE')
            self.assertEqual((a2.parent / ARCHIVE_DIRNAME / '01' / 'original.srt').read_text(encoding='utf-8'), 'TWO')
            self.assertEqual((base / '第一话' / ARCHIVE_DIRNAME).is_dir(), True)
            self.assertEqual((base / '第二话' / ARCHIVE_DIRNAME).is_dir(), True)


    def test_files_batch_exports_only_own_group_audio(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a1 = base / '01.wav'; a2 = base / '02.wav'
            a1.write_bytes(b'x'); a2.write_bytes(b'y')
            g1 = base / 'g1'; g2 = base / 'g2'
            g1.mkdir(); g2.mkdir()
            (g1 / 'translated.srt').write_text('A', encoding='utf-8')
            (g2 / 'translated.srt').write_text('B', encoding='utf-8')
            # kind='files': file_paths lists ALL batch files; export must still only
            # touch this group's own audio (regression: the last export overwrote all)
            batch = {'source': str(base), 'kind': 'files', 'file_paths': [str(a1), str(a2)]}
            gr1 = {'id': 'g001', 'members': [{'rel': '01.wav'}], 'representative': {'rel': '01.wav', 'path': str(a1), 'duration': 1}}
            gr2 = {'id': 'g002', 'members': [{'rel': '02.wav'}], 'representative': {'rel': '02.wav', 'path': str(a2), 'duration': 1}}
            export_group_subtitles(g1, batch, gr1)
            export_group_subtitles(g2, batch, gr2)
            self.assertEqual((base / '01.zh.srt').read_text(encoding='utf-8'), 'A')
            self.assertEqual((base / '02.zh.srt').read_text(encoding='utf-8'), 'B')


    def test_cross_group_paths_are_refused(self):
        from unittest.mock import patch
        import app.subtitle_export as se
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            a1 = base / '01.wav'; a2 = base / '02.wav'
            a1.write_bytes(b'x'); a2.write_bytes(b'y')
            g1 = base / 'g1'; g1.mkdir()
            (g1 / 'translated.srt').write_text('A', encoding='utf-8')
            batch = {'source': str(base), 'kind': 'files', 'file_paths': [str(a1), str(a2)],
                     'groups': [{'id': 'g001', 'members': [{'rel': '01.wav'}]},
                                {'id': 'g002', 'members': [{'rel': '02.wav'}]}]}
            gr1 = {'id': 'g001', 'members': [{'rel': '01.wav'}],
                   'representative': {'rel': '01.wav', 'path': str(a1)}}
            # simulate a regression that hands us batch-wide paths
            with patch.object(se, '_audio_paths', lambda b, g: [a1, a2]):
                rec = se.export_group_subtitles(g1, batch, gr1)
            self.assertTrue((base / '01.zh.srt').exists())
            self.assertFalse((base / '02.zh.srt').exists())  # owned guard blocked it
            self.assertTrue(any('不属于本组' in e for e in rec.get('errors', [])))


if __name__ == '__main__':
    unittest.main()
