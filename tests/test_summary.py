import unittest

from app.summarize import validate_summary, render_story_md, resolve_cue_ref


class SummaryTests(unittest.TestCase):
    cues = [
        {'start': 0.0, 'end': 2.0, 'text': 'One'},
        {'start': 2.0, 'end': 4.0, 'text': 'Two'},
        {'start': 4.0, 'end': 5.0, 'text': 'Three'},
    ]

    def test_refs(self):
        self.assertEqual(resolve_cue_ref('1-2', 3), (1, 2))
        self.assertEqual(resolve_cue_ref(2, 3), (2, 2))
        self.assertIsNone(resolve_cue_ref('1-9', 3))
        self.assertIsNone(resolve_cue_ref('x', 3))

    def test_validate(self):
        raw = {
            'title': 'A', 'logline': 'L', 'synopsis': 'S',
            'characters': [{'name': 'X'}, 'Y'],
            'plot': [{'cues': '1-2', 'title': 't', 'summary': 's'}, {'cues': '1-99', 'summary': 'bad'}],
            'highlights': [{'cues': '3', 'reason': 'r'}],
            'tags': ['a', 3], 'content_warnings': ['w'],
        }
        out, warnings = validate_summary(raw, self.cues)
        self.assertEqual(len(out['plot']), 1)
        self.assertEqual(out['plot'][0]['time_label'], '00:00 - 00:04')
        self.assertEqual(out['highlights'][0]['cue_start'], 3)
        self.assertEqual(len(warnings), 1)
        self.assertIn('# A', render_story_md(out))

    def test_bad_summary_still_returns_structure(self):
        out, warnings = validate_summary({}, self.cues)
        self.assertEqual(out['plot'], [])
        self.assertEqual(out['tags'], [])
        self.assertEqual(warnings, [])


if __name__ == '__main__':
    unittest.main()
