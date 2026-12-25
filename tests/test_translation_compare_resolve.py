import json
import tempfile
import unittest
from pathlib import Path

from app import translation_compare as tc


class ChoiceTests(unittest.TestCase):
    def _item(self):
        return {'id': 1, 'translated': '你好', 'chickenrice': '您好', 'different': True,
                'similarity': 0.5, 'original': 'こんにちは'}

    def test_choose_left_right_custom_drop(self):
        it = self._item()
        self.assertEqual(tc.choose_final_text(it, 'translated'), ('你好', 'translated'))
        self.assertEqual(tc.choose_final_text(it, 'chickenrice'), ('您好', 'chickenrice'))
        self.assertEqual(tc.choose_final_text(it, 'custom', ' 自定义 '), ('自定义', 'custom'))
        self.assertEqual(tc.choose_final_text(it, 'drop'), ('', 'dropped'))
        with self.assertRaises(ValueError):
            tc.choose_final_text(it, 'nope')
        with self.assertRaises(ValueError):
            tc.choose_final_text(it, 'custom', '  ')

    def test_empty_candidate_refused(self):
        it = {'id': 1, 'translated': '', 'chickenrice': '', 'different': True}
        with self.assertRaises(ValueError):
            tc.choose_final_text(it, 'translated')
        with self.assertRaises(ValueError):
            tc.choose_final_text(it, 'chickenrice')

    def test_set_choice_marks_reviewed_and_refresh_stats(self):
        compare = {'items': [
            {'id': 1, 'translated': '你好', 'chickenrice': '您好', 'different': True},
            {'id': 2, 'translated': '再见', 'chickenrice': '再见', 'different': False},
            {'id': 3, 'translated': '甲', 'chickenrice': '乙', 'different': True},
        ]}
        tc.set_choice(compare['items'][0], 'chickenrice')
        self.assertEqual(compare['items'][0]['final_text'], '您好')
        self.assertEqual(compare['items'][0]['final_source'], 'chickenrice')
        self.assertTrue(compare['items'][0]['reviewed'])
        st = tc.refresh_stats(compare)
        self.assertEqual(st['reviewed'], 1)
        self.assertEqual(st['unresolved'], 1)


class WriteFinalTests(unittest.TestCase):
    def test_write_final_translation_updates_all_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            gd = Path(d)
            items = [
                {'start': 0, 'end': 2, 'text': '你好', 'original': 'こんにちは'},
                {'start': 2, 'end': 4, 'text': '再见', 'original': 'さようなら'},
            ]
            (gd / 'translation.json').write_text(json.dumps({'items': items}, ensure_ascii=False), encoding='utf-8')
            qa = tc.write_final_translation(gd, 1, '您好')
            self.assertIn('total', qa)
            items2 = json.loads((gd / 'translation.json').read_text(encoding='utf-8'))['items']
            self.assertEqual(items2[0]['text'], '您好')
            self.assertEqual(items2[1]['text'], '再见')
            zt = (gd / 'translated.srt').read_text(encoding='utf-8')
            self.assertIn('您好', zt)
            self.assertIn('再见', zt)
            bt = (gd / 'bilingual.srt').read_text(encoding='utf-8')
            self.assertIn('こんにちは', bt)
            self.assertIn('您好', bt)
            self.assertTrue((gd / 'translation_qa.json').is_file())

    def test_out_of_range_raises(self):
        with tempfile.TemporaryDirectory() as d:
            gd = Path(d)
            (gd / 'translation.json').write_text(json.dumps({'items': []}), encoding='utf-8')
            with self.assertRaises(ValueError):
                tc.write_final_translation(gd, 1, 'x')


class AutoAcceptTests(unittest.TestCase):
    def test_unreviewed_use_left_text_and_keep_existing_choices(self):
        compare = {'items': [
            {'id': 1, 'translated': '左侧1', 'chickenrice': '右1'},
            {'id': 2, 'translated': '左侧2', 'chickenrice': '右2', 'reviewed': True,
             'final_source': 'chickenrice', 'final_text': '右2'},
            {'id': 3, 'translated': '', 'chickenrice': '右3'},
        ]}
        n = tc.auto_accept_unreviewed(compare)
        self.assertEqual(n, 1)
        self.assertEqual(compare['items'][0]['final_text'], '左侧1')
        self.assertEqual(compare['items'][0]['final_source'], 'translated')
        self.assertTrue(compare['items'][0]['reviewed'])
        self.assertEqual(compare['items'][1]['final_source'], 'chickenrice')
        self.assertFalse(compare['items'][2].get('reviewed', False))
        self.assertEqual(compare['stats']['reviewed'], 2)


class ApplyAllTests(unittest.TestCase):
    def _setup(self, gd):
        items = [{'start': 0, 'end': 2, 'text': '左1', 'original': 'a'},
                 {'start': 2, 'end': 4, 'text': '左2', 'original': 'b'}]
        (gd / 'translation.json').write_text(json.dumps({'items': items}, ensure_ascii=False), encoding='utf-8')
        cmp = {'items': [
            {'id': 1, 'start': 0, 'end': 2, 'original': 'a', 'translated': '左1', 'chickenrice': '右1', 'different': True},
            {'id': 2, 'start': 2, 'end': 4, 'original': 'b', 'translated': '左2', 'chickenrice': '右2', 'different': True}]}
        (gd / 'translation_compare.json').write_text(json.dumps(cmp, ensure_ascii=False), encoding='utf-8')

    def test_apply_all_right(self):
        with tempfile.TemporaryDirectory() as d:
            gd = Path(d); self._setup(gd)
            n = tc.apply_all_and_persist(gd, 'chickenrice')
            self.assertEqual(n, 2)
            tr = json.loads((gd / 'translation.json').read_text(encoding='utf-8'))['items']
            self.assertEqual([x['text'] for x in tr], ['右1', '右2'])
            self.assertIn('右1', (gd / 'translated.srt').read_text(encoding='utf-8'))
            c = json.loads((gd / 'translation_compare.json').read_text(encoding='utf-8'))
            self.assertTrue(all(i['reviewed'] for i in c['items']))
            self.assertEqual(c['stats']['reviewed'], 2)

    def test_apply_all_left(self):
        with tempfile.TemporaryDirectory() as d:
            gd = Path(d); self._setup(gd)
            n = tc.apply_all_and_persist(gd, 'translated')
            self.assertEqual(n, 2)
            tr = json.loads((gd / 'translation.json').read_text(encoding='utf-8'))['items']
            self.assertEqual([x['text'] for x in tr], ['左1', '左2'])

    def test_apply_all_skips_empty_side(self):
        with tempfile.TemporaryDirectory() as d:
            gd = Path(d); self._setup(gd)
            c = json.loads((gd / 'translation_compare.json').read_text(encoding='utf-8'))
            c['items'][1]['chickenrice'] = ''
            (gd / 'translation_compare.json').write_text(json.dumps(c, ensure_ascii=False), encoding='utf-8')
            n = tc.apply_all_and_persist(gd, 'chickenrice')
            self.assertEqual(n, 1)
            c2 = json.loads((gd / 'translation_compare.json').read_text(encoding='utf-8'))
            self.assertTrue(c2['items'][0]['reviewed'])
            self.assertFalse(c2['items'][1].get('reviewed', False))

    def test_bad_choice_raises(self):
        with tempfile.TemporaryDirectory() as d:
            gd = Path(d); self._setup(gd)
            with self.assertRaises(ValueError):
                tc.apply_all_and_persist(gd, 'nope')


if __name__ == '__main__':
    unittest.main()
