import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config


class PortablePathTests(unittest.TestCase):
    def test_relative_paths_roundtrip_in_app_folder(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            data = base / 'data'
            data.mkdir()
            (base / 'models').mkdir()
            (base / 'models' / 'x.pt').write_bytes(b'x')
            (base / '.vendor').mkdir()
            with patch.object(config, 'DATA_DIR', data), \
                 patch.object(config, 'SETTINGS_FILE', data / 'settings.json'), \
                 patch.object(config, 'BATCHES_DIR', data / 'batches'), \
                 patch.object(config, 'UPLOADS_DIR', data / 'uploads'):
                config.save_settings({
                    'whisper_model_path': str(base / 'models' / 'x.pt'),
                    'asr_bootstrap_paths': [str(base / '.vendor')],
                    'ffmpeg_path': r'C:\\external\\ffmpeg.exe',
                })
                raw = json.loads((data / 'settings.json').read_text(encoding='utf-8'))
                self.assertEqual(Path(raw['whisper_model_path']), Path('models') / 'x.pt')
                self.assertEqual(Path(raw['asr_bootstrap_paths'][0]), Path('.vendor'))
                self.assertEqual(raw['ffmpeg_path'], r'C:\\external\\ffmpeg.exe')
                loaded = config.load_settings()
                self.assertEqual(Path(loaded['whisper_model_path']), (base / 'models' / 'x.pt').resolve())
                self.assertEqual(Path(loaded['asr_bootstrap_paths'][0]), (base / '.vendor').resolve())


if __name__ == '__main__':
    unittest.main()
