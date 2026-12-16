import unittest

from app.chickenrice_translate import align_translation_segments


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


if __name__ == '__main__':
    unittest.main()
