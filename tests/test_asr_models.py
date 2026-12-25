import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import asr_models, vram
from app.asr_runner import worker_config
from app.config import DEFAULT_SETTINGS
from app.consensus import units_for_engine
from app.vram import estimate_model_vram


class AsrModelDiscoveryTests(unittest.TestCase):
    def _make_tree(self, root: Path):
        q = root / 'Qwen3-ASR-Custom'
        q.mkdir(parents=True)
        (q / 'config.json').write_text(
            '{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_asr"}}', encoding='utf-8')
        (q / 'model.safetensors').write_bytes(b'0' * 2048)
        a = root / 'Qwen3-ForcedAligner-X'
        a.mkdir()
        (a / 'config.json').write_text(
            '{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_forced_aligner"}}', encoding='utf-8')
        (root / 'whisper-turbo.pt').write_bytes(b'1' * 2048)
        (root / 'nested').mkdir()
        (root / 'nested' / 'tiny-model.pt').write_bytes(b'2' * 2048)
        ct = root / 'whisper-large-v2-translate-zh-v0.2-st-ct2'
        ct.mkdir()
        (ct / 'config.json').write_text('{}', encoding='utf-8')
        (ct / 'model.bin').write_bytes(b'3' * 4096)
        ct2 = root / 'whisper-ja-1.5B-ct2'
        ct2.mkdir()
        (ct2 / 'config.json').write_text('{}', encoding='utf-8')
        (ct2 / 'model.bin').write_bytes(b'4' * 4096)

    def test_discover_custom_models_and_skip_aligner(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._make_tree(root)
            settings = {'qwen_asr_dir': str(root / 'missing-qwen'), 'whisper_model_path': str(root / 'missing.pt'),
                        'custom_models_dir': str(root)}
            models = asr_models.discover_models(settings, models_dir_override=root)
            # built-in qwen3/whisper are HIDDEN because those paths are missing
            self.assertFalse(any(m['id'] in ('qwen3', 'whisper') and not m.get('custom') for m in models))
            custom = [m for m in models if m.get('custom')]
            self.assertEqual(len(custom), 5)
            self.assertFalse(any('ForcedAligner' in m['label'] for m in models))
            self.assertTrue(any(m['backend'] == 'qwen3' and 'Qwen3-ASR-Custom' in m['label'] for m in custom))
            self.assertEqual(sum(1 for m in custom if m['backend'] == 'whisper'), 2)
            fw = [m for m in custom if m['backend'] == 'faster_whisper']
            self.assertEqual(len(fw), 2)
            cr = next(m for m in fw if 'translate' in m['label'] or m.get('translate_capable'))
            self.assertEqual(cr['task'], 'translate')
            self.assertTrue(cr['translate_capable'])
            self.assertIn('海南鸡饭', cr['label'])
            self.assertEqual(len(asr_models.chickenrice_models(settings)), 1)
            self.assertEqual(asr_models.engine_ids(settings), [m['id'] for m in asr_models.discover_models(settings, models_dir_override=root)])
            self.assertEqual(asr_models.backend_for(custom[0]['id'], settings), custom[0]['backend'])

    def test_builtin_only_when_files_exist(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._make_tree(root)
            s_missing = {'qwen_asr_dir': str(root / 'nope-qwen'),
                         'whisper_model_path': str(root / 'nope.pt'), 'custom_models_dir': str(root)}
            ms = asr_models.discover_models(s_missing, models_dir_override=root)
            self.assertFalse(any(m['id'] == 'qwen3' for m in ms))
            self.assertFalse(any(m['id'] == 'whisper' for m in ms))
            s_present = {'qwen_asr_dir': str(root / 'Qwen3-ASR-Custom'),
                         'whisper_model_path': str(root / 'whisper-turbo.pt'), 'custom_models_dir': str(root)}
            mp = asr_models.discover_models(s_present, models_dir_override=root)
            self.assertEqual(mp[0]['id'], 'qwen3')
            self.assertEqual(mp[1]['id'], 'whisper')

    def test_units_for_custom_engine_uses_payload_backend(self):
        payload = {'backend': 'qwen3', 'text': 'abc', 'items': [{'start': 0, 'end': 1, 'text': 'ab'}]}
        units = units_for_engine(payload, 'qwen3__custom-abc123', 5.0)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]['text'], 'ab')
        # Pre-feature payload without backend keeps old behavior.
        old = {'segments': [{'start': 0, 'end': 1, 'text': 'hello'}]}
        self.assertEqual(units_for_engine(old, 'whisper', 5.0)[0]['text'], 'hello')
        fw = {'backend': 'faster_whisper', 'segments': [{'start': 0, 'end': 2, 'text': 'これ'}]}
        u = units_for_engine(fw, 'fw__chickenrice-abc123', 5.0)
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0]['text'], 'これ')

    def test_worker_config_uses_custom_model_path_and_backend(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._make_tree(root)
            s = dict(DEFAULT_SETTINGS)
            s.update({'custom_models_dir': str(root), 'qwen_asr_dir': str(root / 'missing'),
                      'whisper_model_path': str(root / 'missing.pt'), 'qwen_aligner_dir': '',
                      'qwen_device': 'cuda', 'whisper_device': 'cuda', 'qwen_batch_size': 3})
            models = asr_models.discover_models(s)
            q = next(m for m in models if m.get('custom') and m['backend'] == 'qwen3')
            w = next(m for m in models if m.get('custom') and m['backend'] == 'whisper')
            qc = worker_config(q['id'], s)
            self.assertEqual(qc['qwen_asr_dir'], q['path'])
            self.assertEqual(qc['qwen_batch_size'], 3)
            wc = worker_config(w['id'], s)
            self.assertEqual(wc['whisper_model_path'], w['path'])
            f = next(m for m in models if m.get('custom') and m['backend'] == 'faster_whisper' and m.get('translate_capable'))
            fc = worker_config(f['id'], s)
            self.assertEqual(fc['fw_model_path'], f['path'])
            self.assertEqual(fc['fw_task'], 'translate')
            self.assertEqual(fc['fw_device'], 'auto')
            self.assertEqual(fc['fw_compute_type'], 'auto')
            s['asr_device'] = 'cuda'
            self.assertEqual(worker_config(f['id'], s)['fw_device'], 'cuda')

    def test_custom_tier_rules_overrides_and_gpu_adaptation(self):
        s = dict(DEFAULT_SETTINGS)
        s.update({
            'asr_tier_light_mb': 1024, 'asr_tier_medium_mb': 2048,
            'asr_vram_warn_percent': 50, 'asr_vram_reserve_mb': 100,
            'asr_model_vram_overrides': {'qwen3': 5000},
            'asr_model_tier_labels': {'qwen3': '超重档'},
        })
        self.assertEqual(vram.tier_for(1024, s), '轻档')
        self.assertEqual(vram.tier_for(1500, s), '中档')
        self.assertEqual(vram.tier_for(2049, s), '重档')
        self.assertEqual(vram.effective_vram_mb('qwen3', s), 5000)
        self.assertEqual(vram.tier_label_for('qwen3', 5000, s), '超重档')
        small = {'name': 'Test GPU 8GB', 'total_mb': 8192, 'used_mb': 0, 'free_mb': 8192}
        big = {'name': 'Test GPU 24GB', 'total_mb': 24576, 'used_mb': 0, 'free_mb': 24576}
        with patch('app.vram.gpu_info', return_value=small):
            p_small = vram.preflight(s, ['qwen3'])
        with patch('app.vram.gpu_info', return_value=big):
            p_big = vram.preflight(s, ['qwen3'])
        self.assertTrue(p_small['warnings'])
        self.assertFalse(p_big['warnings'])
        self.assertEqual(p_small['models'][0]['tier'], '超重档')
        self.assertEqual(p_small['tier_rules']['warn_percent'], 50)

    def test_vram_estimate_uses_real_model_size(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'foo.pt').write_bytes(b'x' * (20 * 1024 * 1024))
            settings = {'whisper_model_path': '', 'qwen_asr_dir': '', 'custom_models_dir': str(root),
                        'qwen_aligner_dir': '', 'qwen_batch_size': 4}
            models = asr_models.discover_models(settings)
            w = next(m for m in models if m.get('custom') and m['backend'] == 'whisper')
            est = estimate_model_vram(w['id'], settings)
            self.assertIsNotNone(est)
            self.assertGreater(est, 900)


    def test_aligner_auto_detected_from_models_folder(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._make_tree(root)
            settings = {'qwen_asr_dir': str(root / 'missing-qwen'), 'whisper_model_path': str(root / 'missing.pt'),
                        'custom_models_dir': str(root), 'qwen_aligner_dir': ''}
            models = asr_models.discover_models(settings)
            # built-in qwen3 is hidden because its path is missing; the custom Qwen3
            # model still gets the auto-detected aligner from the models folder.
            self.assertFalse(any(m['id'] == 'qwen3' and not m.get('custom') for m in models))
            cq = next(m for m in models if m.get('custom') and m['backend'] == 'qwen3')
            self.assertTrue(cq['aligner'])
            self.assertIn('ForcedAligner', cq['aligner'])

    def test_vram_estimate_is_calibrated_to_measured_peaks(self):
        # openai-whisper (.pt) uses PyTorch CUDA context + decoder buffers; measured
        # peaks on RTX 5080 were ~11.7 GB for large-v2/v3 and ~5.6 GB for turbo,
        # far above the old weight-size-only estimate (~3.9 / 2.5 GB).
        from app import vram as vram_mod
        with patch.object(asr_models, 'get_model', return_value={'backend': 'whisper', 'path': 'large-v3.pt'}), \
                patch.object(vram_mod, '_file_mb', return_value=2944.0):
            self.assertGreater(vram.estimate_model_vram('whisper', {}), 11000)
        with patch.object(asr_models, 'get_model', return_value={'backend': 'whisper', 'path': 'large-v3-turbo.pt'}), \
                patch.object(vram_mod, '_file_mb', return_value=1543.0):
            turbo = vram.estimate_model_vram('whisper', {})
            self.assertGreater(turbo, 5000)
            self.assertLess(turbo, 6500)
        with patch.object(asr_models, 'get_model', return_value={'backend': 'faster_whisper', 'path': 'models/ct2'}), \
                patch.object(vram_mod, '_file_mb', return_value=2944.0):
            ct2 = vram.estimate_model_vram('fw__ct2', {})
            self.assertGreater(ct2, 3800)
            self.assertLess(ct2, 5000)

    def test_open_models_folder_creates_dir_and_launches_explorer(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'models'
            with patch('app.asr_models.os.startfile', create=True) as fake_start:
                ok, info = asr_models.open_models_folder({'custom_models_dir': str(target)})
            self.assertTrue(ok, info)
            self.assertEqual(info, str(target.resolve()))
            self.assertTrue(target.is_dir())
            fake_start.assert_called_once_with(str(target.resolve()))

    def test_translate_only_detection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._make_tree(root)
            s = dict(DEFAULT_SETTINGS)
            s.update({'custom_models_dir': str(root), 'qwen_asr_dir': str(root / 'missing'),
                      'whisper_model_path': str(root / 'missing.pt'), 'qwen_aligner_dir': ''})
            models = asr_models.discover_models(s)
            cr = next(m for m in models if m.get('translate_capable'))
            other_ct2 = next(m for m in models if m['backend'] == 'faster_whisper' and not m.get('translate_capable'))
            self.assertTrue(asr_models.is_translate_only(cr['id'], s))
            self.assertFalse(asr_models.is_translate_only(other_ct2['id'], s))
            self.assertFalse(asr_models.is_translate_only('whisper', s))
            self.assertFalse(asr_models.is_translate_only('qwen3', s))
            self.assertFalse(asr_models.is_translate_only('does-not-exist', s))


    def test_engine_id_is_relative_to_models_dir(self):
        # same relative layout under two DIFFERENT absolute roots must yield the
        # SAME engine id (this is what stops the '模型未找到' ghost after moving).
        ids = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                (root / 'whisper-turbo.pt').write_bytes(b'1' * 2048)
                s = {'qwen_asr_dir': '', 'whisper_model_path': '', 'custom_models_dir': str(root)}
                ms = asr_models.discover_models(s, models_dir_override=root)
                ids.append([m['id'] for m in ms if m.get('custom')])
        self.assertEqual(ids[0], ids[1])
        self.assertTrue(ids[0])

    def test_resolve_engine_maps_legacy_absolute_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'whisper-turbo.pt').write_bytes(b'1' * 2048)
            s = {'qwen_asr_dir': '', 'whisper_model_path': '', 'custom_models_dir': str(root)}
            real = [m['id'] for m in asr_models.discover_models(s, models_dir_override=root) if m.get('custom')][0]
            legacy = asr_models._engine_prefix(real) + '-deadbe'  # old wrong hash
            self.assertEqual(asr_models.resolve_engine(legacy, s), real)
            self.assertEqual(asr_models.get_model(legacy, s)['id'], real)


if __name__ == '__main__':
    unittest.main()
