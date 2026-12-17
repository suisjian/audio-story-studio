import unittest
from unittest.mock import patch

from app.config import DEFAULT_SETTINGS, normalize_batch_options, batch_options_from_settings
from app.asr_runner import worker_config
from app.llm import provider_problem
from app.consensus import public_conflicts
from app.translate import translate_conflict_choices


class OptionTests(unittest.TestCase):
    def test_normalize(self):
        o = normalize_batch_options({'asr_count': 1, 'asr_compare': True})
        self.assertEqual(o['asr_count'], 1)
        self.assertFalse(o['asr_compare'])
        o = normalize_batch_options({'asr_count': '2', 'asr_compare': True, 'translation_provider': 'local',
                                     'do_summary': True, 'summary_provider': 'inherit'})
        self.assertEqual(o['asr_count'], 2)
        self.assertTrue(o['asr_compare'])
        self.assertEqual(o['translation_provider'], 'local')
        self.assertEqual(o['summary_provider'], 'deepseek')  # legacy 'inherit' -> summary's own DeepSeek config
        self.assertEqual(normalize_batch_options({'translation_provider': 'nonsense'})['translation_provider'], 'deepseek')
        self.assertEqual(normalize_batch_options({'summary_provider': 'custom'})['summary_provider'], 'custom')
        self.assertEqual(normalize_batch_options({'summary_provider': 'chickenrice'})['summary_provider'], 'deepseek')

    def test_defaults(self):
        s = dict(DEFAULT_SETTINGS)
        s.update({'asr_count': 2, 'asr_compare': False, 'translation_provider': 'local', 'do_summary': False,
                  'summary_provider': 'local'})
        o = batch_options_from_settings(s)
        self.assertEqual(o['asr_compare'], False)
        self.assertEqual(o['translation_provider'], 'local')
        self.assertFalse(o['do_summary'])

    def test_qwen_worker_device_config(self):
        s = dict(DEFAULT_SETTINGS)
        self.assertEqual(s['asr_device'], 'auto')
        s.update({'asr_device': 'cuda', 'qwen_batch_size': 4})
        cfg = worker_config('qwen3', s)
        self.assertEqual(cfg['qwen_device'], 'cuda')
        self.assertEqual(cfg['qwen_batch_size'], 4)
        s.update({'asr_device': 'cpu', 'qwen_batch_size': 99})
        cfg = worker_config('qwen3', s)
        self.assertEqual(cfg['qwen_device'], 'cpu')
        self.assertEqual(cfg['qwen_batch_size'], 8)
        s.update({'asr_device': 'auto'})
        self.assertEqual(worker_config('qwen3', s)['qwen_device'], 'auto')
        self.assertEqual(worker_config('whisper', s)['whisper_device'], 'auto')
        s.update({'translation_provider': 'local', 'summary_provider': 'custom'})
        o = normalize_batch_options(s)
        self.assertEqual(o['translation_provider'], 'local')
        self.assertEqual(o['summary_provider'], 'custom')
        self.assertEqual(normalize_batch_options({'translation_provider': 'weird'})['translation_provider'], 'deepseek')
        # ChickenRice was removed from translation options; legacy saved value falls back to DeepSeek text translation.
        self.assertEqual(normalize_batch_options({'translation_provider': 'chickenrice'})['translation_provider'], 'deepseek')

    def test_provider_problem(self):
        s = dict(DEFAULT_SETTINGS)
        self.assertIsNotNone(provider_problem(s, 'deepseek'))
        s['deepseek_api_key'] = 'x'
        self.assertIsNone(provider_problem(s, 'deepseek'))
        s['local_llm_model'] = ''
        self.assertIsNotNone(provider_problem(s, 'local'))
        s['local_llm_model'] = 'qwen2.5:7b'
        self.assertIsNone(provider_problem(s, 'local'))
        self.assertIsNotNone(provider_problem(s, 'custom'))
        s['custom_llm_base_url'] = 'https://relay.example/v1'
        s['custom_llm_model'] = 'relay-model'
        self.assertIsNone(provider_problem(s, 'custom'))
        # ChickenRice is no longer a text-translation / summary LLM provider.
        self.assertIsNotNone(provider_problem(s, 'chickenrice'))
        self.assertIsNotNone(provider_problem(s, 'chickenrice', purpose='summary'))

    def test_provider_problem_summary_is_independent(self):
        s = dict(DEFAULT_SETTINGS)
        # Translation keys do not satisfy the summary provider.
        self.assertIsNotNone(provider_problem(s, 'deepseek'))
        s['deepseek_api_key'] = 'translation-key'
        self.assertIsNone(provider_problem(s, 'deepseek'))
        self.assertIsNotNone(provider_problem(s, 'deepseek', purpose='summary'))
        s['summary_deepseek_api_key'] = 'summary-key'
        self.assertIsNone(provider_problem(s, 'deepseek', purpose='summary'))
        # custom: translation config is independent from summary config.
        s['custom_llm_base_url'] = 'https://relay.example/v1'
        s['custom_llm_model'] = 'relay-model'
        self.assertIsNone(provider_problem(s, 'custom'))
        self.assertIsNotNone(provider_problem(s, 'custom', purpose='summary'))
        s['summary_custom_llm_base_url'] = 'https://summary-relay.example/v1'
        s['summary_custom_llm_model'] = 'summary-model'
        self.assertIsNone(provider_problem(s, 'custom', purpose='summary'))
        # local: translation model name does not configure summary.
        s['local_llm_model'] = 'translation-local'
        self.assertIsNone(provider_problem(s, 'local'))
        self.assertIsNotNone(provider_problem(s, 'local', purpose='summary'))
        s['summary_local_llm_model'] = 'summary-local'
        self.assertIsNone(provider_problem(s, 'local', purpose='summary'))
        # chickenrice is not a summary provider.
        self.assertIsNotNone(provider_problem(s, 'chickenrice', purpose='summary'))

    def test_translate_conflict_choices(self):
        c = {'units': [
            {'id': 'u1', 'needs_review': True, 'start': 0.0, 'end': 1.0, 'primary_text': 'A', 'secondary_text': 'B'},
            {'id': 'u2', 'needs_review': True, 'start': 1.0, 'end': 2.0, 'primary_text': 'B', 'secondary_text': 'C'},
            {'id': 'u3', 'needs_review': False, 'start': 2.0, 'end': 3.0, 'primary_text': 'D', 'secondary_text': ''},
        ]}
        def fake_translate(cues, settings, **kw):
            return [{'start': 0, 'end': 1, 'text': '译:' + q['text'], 'original': q['text']} for q in cues]
        with patch('app.translate.translate_cues', side_effect=fake_translate):
            info = translate_conflict_choices(c, dict(DEFAULT_SETTINGS), provider='deepseek')
        self.assertEqual(info['units'], 2)
        self.assertEqual(info['texts'], 3)  # A, B, C (B reused)
        self.assertEqual(c['units'][0]['primary_text_zh'], '译:A')
        self.assertEqual(c['units'][0]['secondary_text_zh'], '译:B')
        self.assertEqual(c['units'][1]['primary_text_zh'], '译:B')
        self.assertEqual(c['units'][1]['secondary_text_zh'], '译:C')
        self.assertNotIn('primary_text_zh', c['units'][2])
        pub = public_conflicts({'units': [dict(c['units'][0], reviewed=False, final_text='A', final_source='primary')]})
        self.assertEqual(pub[0]['primary_text_zh'], '译:A')


if __name__ == '__main__':
    unittest.main()
