import unittest

from app import config


class SummaryConfigTests(unittest.TestCase):
    def test_legacy_settings_seed_independent_summary_config_once(self):
        raw = {
            'deepseek_api_key': 'old-key', 'deepseek_base_url': 'https://old.example/v1',
            'deepseek_model': 'old-model', 'deepseek_temperature': 0.3,
            'custom_llm_base_url': 'https://old-relay/v1', 'custom_llm_model': 'old-relay-model',
            'custom_llm_api_key': 'old-relay-key', 'local_llm_model': 'old-local',
            'local_llm_base_url': 'http://127.0.0.1:11434/v1', 'local_llm_api_key': 'old-local-key',
            'summary_provider': 'inherit',
        }
        data = dict(config.DEFAULT_SETTINGS)
        data.update(raw)
        config._migrate_summary_settings(data, raw)
        self.assertEqual(data['summary_provider'], 'deepseek')
        self.assertEqual(data['summary_deepseek_api_key'], 'old-key')
        self.assertEqual(data['summary_deepseek_base_url'], 'https://old.example/v1')
        self.assertEqual(data['summary_deepseek_model'], 'old-model')
        self.assertEqual(data['summary_custom_llm_api_key'], 'old-relay-key')
        self.assertEqual(data['summary_custom_llm_base_url'], 'https://old-relay/v1')
        self.assertEqual(data['summary_custom_llm_model'], 'old-relay-model')
        self.assertEqual(data['summary_local_llm_api_key'], 'old-local-key')
        self.assertEqual(data['summary_local_llm_model'], 'old-local')

        # Once summary_* keys exist, changing translation config must never overwrite summary config.
        raw2 = dict(raw)
        raw2.update({'deepseek_api_key': 'new-translation-key', 'summary_deepseek_api_key': 'summary-own-key',
                     'summary_provider': 'custom'})
        data2 = dict(config.DEFAULT_SETTINGS)
        data2.update(raw2)
        config._migrate_summary_settings(data2, raw2)
        self.assertEqual(data2['summary_deepseek_api_key'], 'summary-own-key')
        self.assertEqual(data2['summary_provider'], 'custom')

    def test_public_settings_masks_summary_keys(self):
        s = dict(config.DEFAULT_SETTINGS)
        s.update({'deepseek_api_key': 't-key-1234', 'summary_deepseek_api_key': 's-key-5678',
                  'summary_custom_llm_api_key': 'sc-key-9999', 'summary_local_llm_api_key': 'sl-key-0000'})
        p = config.public_settings(s)
        for secret in ('deepseek_api_key', 'summary_deepseek_api_key', 'summary_custom_llm_api_key', 'summary_local_llm_api_key'):
            self.assertNotIn(secret, p)
        self.assertTrue(p['summary_deepseek_api_key_set'])
        self.assertEqual(p['summary_deepseek_api_key_hint'], '***5678')
        self.assertTrue(p['summary_custom_llm_api_key_set'])
        self.assertTrue(p['summary_local_llm_api_key_set'])
        self.assertEqual(p['deepseek_api_key_hint'], '***1234')


    def test_legacy_chickenrice_translation_provider_falls_back_to_deepseek(self):
        raw = {'translation_provider': 'chickenrice', 'summary_provider': 'inherit'}
        data = dict(config.DEFAULT_SETTINGS)
        data.update(raw)
        config._migrate_summary_settings(data, raw)
        self.assertEqual(data['translation_provider'], 'deepseek')
        self.assertEqual(data['summary_provider'], 'deepseek')
        # A current explicit text-translation provider is preserved.
        raw2 = {'translation_provider': 'custom', 'summary_provider': 'local'}
        data2 = dict(config.DEFAULT_SETTINGS)
        data2.update(raw2)
        config._migrate_summary_settings(data2, raw2)
        self.assertEqual(data2['translation_provider'], 'custom')


if __name__ == '__main__':
    unittest.main()
