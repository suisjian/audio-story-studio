import unittest
from unittest.mock import patch

import numpy as np

from app import audio_analysis


class _Run:
    def __init__(self, raw):
        self.stdout = raw
        self.stderr = b''
        self.returncode = 0


class AudioAnalysisTests(unittest.TestCase):
    def test_different_stereo_branch_returns_advice(self):
        # Regression: this branch used a trailing comma and tried to unpack
        # two values into kind/suggestion/advice.
        rng = np.random.default_rng(42)
        raw = rng.normal(0, 3000, (2400, 2)).astype('<i2').tobytes()
        with patch.object(audio_analysis, '_run', return_value=_Run(raw)):
            result = audio_analysis.analyze_channels('ffmpeg', 'dummy.wav', 1.0, 2)
        self.assertEqual(result['kind'], 'different')
        self.assertEqual(result['suggestion'], 'mix')
        self.assertTrue(result['advice'].startswith('左右声道差异很大'))

    def test_same_stereo_branch_returns_advice(self):
        x = np.linspace(-4000, 4000, 2400).astype('<i2')
        raw = np.stack([x, x], axis=1).tobytes()
        with patch.object(audio_analysis, '_run', return_value=_Run(raw)):
            result = audio_analysis.analyze_channels('ffmpeg', 'dummy.wav', 1.0, 2)
        self.assertEqual(result['kind'], 'same')
        self.assertEqual(result['suggestion'], 'left')


if __name__ == '__main__':
    unittest.main()
