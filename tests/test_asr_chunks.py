import tempfile
import unittest
from pathlib import Path

import numpy as np

import asr_worker as w


class ChunkTests(unittest.TestCase):
    def test_short_audio_single_chunk(self):
        audio = np.zeros(10 * 16000, dtype=np.float32)
        self.assertEqual(w._chunk_bounds(audio), [(0, len(audio))])

    def test_long_audio_cuts_at_silence_and_covers(self):
        sr = 16000
        n = 300 * sr
        rng = np.random.default_rng(0)
        audio = rng.normal(0, 0.3, n).astype(np.float32)
        audio[int(119.8 * sr):int(120.3 * sr)] *= 0.001  # quiet gap near 120s
        bounds = w._chunk_bounds(audio)
        self.assertGreater(len(bounds), 1)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], n)
        for a, b in zip(bounds, bounds[1:]):
            self.assertEqual(a[1], b[0])
        cut_sec = bounds[0][1] / sr
        self.assertTrue(119.0 <= cut_sec <= 121.0, cut_sec)

    def test_parts_roundtrip_and_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'asr_x.json'
            bounds = [(0, 100), (100, 200)]
            chunks = {'0': [{'start': 0.0, 'end': 1.0, 'text': 'a'}]}
            w._save_parts(out, bounds, chunks, 'ja')
            self.assertEqual(w._load_parts(out, bounds), (chunks, 'ja'))
            self.assertEqual(w._load_parts(out, [(0, 200)]), ({}, None))
            w._drop_parts(out)
            self.assertEqual(w._load_parts(out, bounds), ({}, None))


if __name__ == '__main__':
    unittest.main()
