import unittest

from app.chickenrice_translate import align_translation_segments, build_translation_compare


class ChickenRiceAlignTests(unittest.TestCase):
    def test_proportional_split_across_cues(self):
        cues = [{'start': 0, 'end': 2, 'text': 'a'}, {'start': 2, 'end': 4, 'text': 'b'}, {'start': 4, 'end': 6, 'text': 'c'}]
        segs = [{'start': 0, 'end': 6, 'text': '一二三四五六七八九十'}]
        out = align_translation_segments(cues, segs)
        self.assertEqual(len(out), 3)
        texts = [x['text'] for x in out]
        self.assertTrue(all(texts))
        self.assertEqual(''.join(texts), '一二三四五六七八九十')
        self.assertTrue(len(texts[0]) >= 2 and len(texts[2]) >= 2)

    def test_two_segments_map_to_overlapping_cues(self):
        cues = [{'start': 0, 'end': 5, 'text': 'a'}, {'start': 5, 'end': 10, 'text': 'b'}]
        segs = [{'start': 0, 'end': 5, 'text': '你好'}, {'start': 5, 'end': 10, 'text': '世界'}]
        out = align_translation_segments(cues, segs)
        self.assertEqual([x['text'] for x in out], ['你好', '世界'])
        self.assertEqual(out[0]['original'], 'a')

    def test_no_overlap_falls_back_to_nearest_segment(self):
        cues = [{'start': 6, 'end': 8, 'text': 'a'}]
        segs = [{'start': 0, 'end': 2, 'text': '近邻'}]
        out = align_translation_segments(cues, segs)
        self.assertEqual(out[0]['text'], '近邻')


class TranslationCompareTests(unittest.TestCase):
    def test_build_translation_compare_flags_low_similarity(self):
        cues = [{'start': 0, 'end': 2, 'text': 'こんにちは'}, {'start': 2, 'end': 4, 'text': 'さようなら'}]
        translated = [{'text': '你好'}, {'text': '再见'}]
        direct = [{'text': '您好'}, {'text': '再见'}]
        out = build_translation_compare(cues, translated, direct, translated_provider='DeepSeek',
                                        direct_model='海南鸡饭 v2', original_engine='whisper',
                                        original_label='Whisper large-v3', threshold=0.6)
        self.assertEqual(out['stats']['total'], 2)
        self.assertEqual(out['stats']['low_similarity'], 1)
        self.assertTrue(out['items'][0]['different'])
        self.assertFalse(out['items'][1]['different'])
        self.assertEqual(out['items'][1]['similarity'], 1.0)
        self.assertEqual(out['items'][0]['original'], 'こんにちは')
        self.assertEqual(out['direct_model'], '海南鸡饭 v2')
        self.assertEqual(out['translated_provider'], 'DeepSeek')
        self.assertEqual(out['original_engine'], 'whisper')
        self.assertEqual(out['original_label'], 'Whisper large-v3')

    def test_build_translation_compare_handles_empty_and_threshold(self):
        cues = [{'start': 0, 'end': 1, 'text': 'a'}, {'start': 1, 'end': 2, 'text': 'b'}]
        out = build_translation_compare(cues, [{'text': ''}, {'text': '你好'}], [{'text': ''}, {'text': ''}], threshold=0.5)
        self.assertEqual(out['items'][0]['similarity'], 1.0)
        self.assertEqual(out['items'][1]['similarity'], 0.0)
        self.assertEqual(out['stats']['low_similarity'], 1)


if __name__ == '__main__':
    unittest.main()
