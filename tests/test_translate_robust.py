import unittest
from unittest.mock import patch

from app.translate import _salvage_translations, translate_cues


class TranslateRobustTests(unittest.TestCase):
    def test_salvage_truncated_translations_array(self):
        text = '{"translations":[{"id":121,"text":"甲"},{"id":122,"text":"乙"},{"id":123,"t'
        self.assertEqual(_salvage_translations(text), {121: '甲', 122: '乙'})

    def test_translate_cues_recovers_from_truncated_json(self):
        settings = {'translate_batch_chars': 5000, 'translate_batch_cues': 40}
        cues = [{'start': 0, 'end': 1, 'text': 'a'}, {'start': 1, 'end': 2, 'text': 'b'},
                {'start': 2, 'end': 3, 'text': 'c'}]
        partial = '{"translations":[{"id":1,"text":"甲"},{"id":2,"text":"乙"},{"id":3,"t'
        retry = '{"translations":[{"id":3,"text":"丙"}]}'
        with patch('app.translate.chat', side_effect=[partial, partial, partial, retry]):
            out = translate_cues(cues, settings, provider='deepseek')
        self.assertEqual([x['text'] for x in out], ['甲', '乙', '丙'])


if __name__ == '__main__':
    unittest.main()
