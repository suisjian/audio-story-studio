import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config, vram


class VramCalibrationTests(unittest.TestCase):
    def test_record_and_estimate_prefers_measured(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(config, 'DATA_DIR', Path(d)):
                vram.record_calibration('whisper', 'whisper', '', 11000)
                vram.record_calibration('whisper', 'whisper', '', 11500)  # keeps max
                self.assertEqual(vram.get_calibration('whisper', 'whisper', ''), 11500)
                with patch.object(vram.asr_models, 'get_model', return_value={'backend': 'whisper', 'path': 'large-v3.pt'}):
                    est = vram.estimate_model_vram('whisper', dict(config.DEFAULT_SETTINGS))
                self.assertEqual(est, int(round(11500 * 1.05)))
                self.assertTrue(vram.has_calibration('whisper', 'whisper', dict(config.DEFAULT_SETTINGS)))

    def test_ct2_compute_type_factor(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(config, 'DATA_DIR', Path(d)), \
                 patch.object(vram.asr_models, 'get_model', return_value={'backend': 'faster_whisper', 'path': d}), \
                 patch.object(vram, '_file_mb', return_value=1000.0):
                s = dict(config.DEFAULT_SETTINGS)
                s['faster_whisper_compute_type'] = 'float16'
                self.assertEqual(vram.estimate_model_vram('fw__x', s), int(round(1000 * 1.05 + 1250)))
                s['faster_whisper_compute_type'] = 'int8'
                self.assertEqual(vram.estimate_model_vram('fw__x', s), int(round(1000 * 0.55 * 1.05 + 1250)))
                s['faster_whisper_compute_type'] = 'float32'
                self.assertEqual(vram.estimate_model_vram('fw__x', s), int(round(1000 * 2.0 * 1.05 + 1250)))

    def test_auto_uses_any_measured_compute(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(config, 'DATA_DIR', Path(d)):
                vram.record_calibration('fw__x', 'faster_whisper', 'bfloat16', 4200)
                s = dict(config.DEFAULT_SETTINGS)
                s['faster_whisper_compute_type'] = 'auto'
                with patch.object(vram.asr_models, 'get_model', return_value={'backend': 'faster_whisper', 'path': d}):
                    self.assertEqual(vram.estimate_model_vram('fw__x', s), int(round(4200 * 1.05)))
                # explicit int8 with no int8 measurement falls back to formula, not bf16
                s['faster_whisper_compute_type'] = 'int8'
                with patch.object(vram.asr_models, 'get_model', return_value={'backend': 'faster_whisper', 'path': d}), \
                     patch.object(vram, '_file_mb', return_value=1000.0):
                    self.assertEqual(vram.estimate_model_vram('fw__x', s), int(round(1000 * 0.55 * 1.05 + 1250)))


if __name__ == '__main__':
    unittest.main()
