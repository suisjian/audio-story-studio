import io
import unittest

from docx import Document

from app.word_export import build_asr_docx


class WordExportTests(unittest.TestCase):
    def test_qwen3_docx_has_text_and_timestamps(self):
        payload = {
            'backend': 'qwen3', 'model': 'Qwen3-ASR-1.7B', 'language': 'Japanese',
            'text': 'テストです。次の文です。', 'used_aligner': True, 'elapsed': 1.2,
            'items': [{'text': 'テスト', 'start': 0.0, 'end': 0.8},
                      {'text': 'です。', 'start': 0.8, 'end': 1.5}],
        }
        raw = build_asr_docx(payload, 'sample.wav')
        self.assertTrue(raw.startswith(b'PK'))
        doc = Document(io.BytesIO(raw))
        text = '\n'.join(p.text for p in doc.paragraphs)
        self.assertIn('Qwen3-ASR 1.7B 识别结果', text)
        self.assertIn('テストです。', text)
        self.assertIn('次の文です。', text)
        self.assertEqual(len(doc.tables), 1)
        self.assertEqual(len(doc.tables[0].rows), 3)

    def test_whisper_docx(self):
        payload = {'backend': 'whisper', 'language': 'ja', 'text': 'こんにちは。',
                   'segments': [{'start': 1.0, 'end': 2.0, 'text': 'こんにちは。'}]}
        doc = Document(io.BytesIO(build_asr_docx(payload, 'a.wav')))
        self.assertIn('Whisper large-v3 识别结果', doc.paragraphs[0].text)
        self.assertEqual(len(doc.tables[0].rows), 2)


if __name__ == '__main__':
    unittest.main()
