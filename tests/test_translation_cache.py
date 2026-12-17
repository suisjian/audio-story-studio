import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config, translation_cache, translate


class TranslationCacheTests(unittest.TestCase):
    def setUp(self):
        translation_cache.clear()

    def test_key_depends_on_provider_model_glossary_text(self):
        a = translation_cache.make_key('deepseek', 'm', 'hello')
        self.assertEqual(a, translation_cache.make_key('deepseek', 'm', 'hello'))
        self.assertNotEqual(a, translation_cache.make_key('custom', 'm', 'hello'))
        self.assertNotEqual(a, translation_cache.make_key('deepseek', 'm2', 'hello'))
        self.assertNotEqual(a, translation_cache.make_key('deepseek', 'm', 'hello', 'gloss'))
        self.assertNotEqual(a, translation_cache.make_key('deepseek', 'm', 'world'))

    def test_put_get_clear_size(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(config, 'DATA_DIR', Path(d)):
                translation_cache.clear()
                k = translation_cache.make_key('deepseek', 'm', 'x')
                translation_cache.put_many({k: '译x'})
                self.assertEqual(translation_cache.get_many([k]), {k: '译x'})
                self.assertEqual(translation_cache.size(), 1)
                translation_cache.clear()
                self.assertEqual(translation_cache.size(), 0)
                self.assertEqual(translation_cache.get_many([k]), {})

    def test_translate_cues_reuses_cache_and_resumes(self):
        calls = []
        def fake_chat(settings, messages, **kw):
            content = messages[-1]['content']
            ids = []
            for line in content.splitlines():
                if line.startswith('['):
                    ids.append(int(line[1:line.index(']')]))
            calls.append(ids)
            return json.dumps({'translations': [{'id': i, 'text': '译%d' % i} for i in ids]}, ensure_ascii=False)
        cues = [{'start': 0, 'end': 1, 'text': '一句'}, {'start': 1, 'end': 2, 'text': '二句'},
                {'start': 2, 'end': 3, 'text': '三句'}]
        settings = dict(config.DEFAULT_SETTINGS)
        with tempfile.TemporaryDirectory() as d:
            with patch.object(config, 'DATA_DIR', Path(d)), \
                 patch.object(translate, 'chat', fake_chat):
                translation_cache.clear()
                model = settings['deepseek_model']
                k0 = translation_cache.make_key('deepseek', model, '一句')
                translation_cache.put_many({k0: '缓存一句'})
                out = translate.translate_cues(cues, settings, provider='deepseek')
                self.assertEqual(calls, [[2, 3]])
                self.assertEqual([o['text'] for o in out], ['缓存一句', '译2', '译3'])
                calls.clear()
                out2 = translate.translate_cues(cues, settings, provider='deepseek')
                self.assertEqual(calls, [])
                self.assertEqual([o['text'] for o in out2], ['缓存一句', '译2', '译3'])


if __name__ == '__main__':
    unittest.main()
