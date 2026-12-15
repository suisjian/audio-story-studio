import unittest

from app.subtitles import fmt_ts, parse_srt, parse_ts, make_srt


class SubtitleTests(unittest.TestCase):
    def test_time_roundtrip(self):
        for t in [0, 1.234, 3723.456, 90061.001]:
            s = fmt_ts(t)
            self.assertAlmostEqual(parse_ts(s), t, places=2)

    def test_make_and_parse(self):
        cues = [
            {'start': 0, 'end': 1.5, 'text': 'こんにちは。'},
            {'start': 2.25, 'end': 4.5, 'text': '元気ですか？'},
        ]
        text = make_srt(cues)
        back = parse_srt(text)
        self.assertEqual([c['text'] for c in back], ['こんにちは。', '元気ですか？'])
        self.assertAlmostEqual(back[1]['start'], 2.25)

    def test_skips_empty(self):
        text = make_srt([{'start': 0, 'end': 1, 'text': ' '}, {'start': 1, 'end': 2, 'text': 'a'}])
        self.assertEqual(len(parse_srt(text)), 1)


if __name__ == '__main__':
    unittest.main()
