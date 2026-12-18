import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import maintenance, pipeline, translation_cache
from app.store import Store


class _FakeStore:
    LOG_MAX_BYTES = Store.LOG_MAX_BYTES
    LOG_KEEP_BYTES = Store.LOG_KEEP_BYTES

    def __init__(self, root, batches):
        self.root = Path(root)
        self.batches = batches

    def list(self):
        return list(self.batches.values())

    def batch_dir(self, bid):
        return self.root / 'batches' / bid

    def group_dir(self, bid, gid):
        return self.batch_dir(bid) / 'groups' / gid


class LogRotationTests(unittest.TestCase):
    def test_log_rotates_when_oversized(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(Store, 'batch_dir', lambda self, bid: Path(d)):
                s = Store.__new__(Store)
                import threading
                s.lock = threading.RLock()
                p = Path(d) / 'run.log'
                p.write_bytes(b'x' * (Store.LOG_MAX_BYTES + 1000))
                s.log('b', 'new line')
                data = p.read_bytes()
                self.assertLess(len(data), Store.LOG_KEEP_BYTES + 200)
                self.assertIn(b'new line', data)
                self.assertTrue(data.startswith(b'[log rotated]'))


class TranslationCacheCapTests(unittest.TestCase):
    def test_cap_evicts_oldest(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(translation_cache.config, 'DATA_DIR', Path(d)):
                translation_cache.clear()
                try:
                    with patch.object(translation_cache, 'MAX_ENTRIES', 10):
                        translation_cache.put_many({f'k{i}': f'v{i}' for i in range(12)})
                        self.assertEqual(translation_cache.size(), 10)
                        self.assertEqual(translation_cache.get_many(['k0', 'k1']), {})
                        self.assertEqual(translation_cache.get_many(['k11']), {'k11': 'v11'})
                finally:
                    translation_cache.clear()


class SweepTests(unittest.TestCase):
    def test_sweep_removes_finished_artifacts_and_orphans(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            batches = {'b1': {'id': 'b1', 'groups': [{'id': 'g001', 'status': 'done'}, {'id': 'g002', 'status': 'pending'}]}}
            fake = _FakeStore(root, batches)
            gd1 = fake.group_dir('b1', 'g001'); gd1.mkdir(parents=True)
            gd2 = fake.group_dir('b1', 'g002'); gd2.mkdir(parents=True)
            (gd1 / 'prepared.wav').write_bytes(b'a' * 5000)
            (gd1 / 'asr_whisper.json.parts.json').write_text('{}')
            (gd1 / 'asr_whisper.json').write_text('{"segments": [1]}')
            (gd1 / 'original.srt').write_text('KEEP')
            (gd2 / 'prepared.wav').write_bytes(b'b' * 3000)  # pending group: keep
            (gd2 / 'asr_x.json.parts.json').write_text('{}')  # unfinished: keep
            bd = fake.batch_dir('b1')
            (bd / 'run.log').write_bytes(b'y' * (Store.LOG_MAX_BYTES + 500))
            (bd / 'batch.json.tmp').write_text('stale')
            up = root / 'uploads' / 'gone-batch'; up.mkdir(parents=True)
            (up / 'a.wav').write_bytes(b'c' * 2000)
            (root / 'settings.json.tmp').write_text('stale')
            with patch.object(maintenance, 'store', fake), \
                 patch.object(maintenance.config, 'UPLOADS_DIR', root / 'uploads'), \
                 patch.object(maintenance.config, 'DATA_DIR', root), \
                 patch.object(maintenance.pipeline, 'is_running', return_value=False):
                rec = maintenance.sweep()
            self.assertFalse((gd1 / 'prepared.wav').exists())
            self.assertFalse((gd1 / 'asr_whisper.json.parts.json').exists())
            self.assertEqual((gd1 / 'original.srt').read_text(), 'KEEP')
            self.assertTrue((gd2 / 'prepared.wav').exists())
            self.assertTrue((gd2 / 'asr_x.json.parts.json').exists())
            self.assertLess((bd / 'run.log').stat().st_size, Store.LOG_KEEP_BYTES + 100)
            self.assertFalse((bd / 'batch.json.tmp').exists())
            self.assertFalse((root / 'settings.json.tmp').exists())
            self.assertFalse((root / 'uploads' / 'gone-batch').exists())
            self.assertGreater(rec['files'], 0)
            self.assertGreater(rec['freed_bytes'], 0)

    def test_sweep_skips_running_batch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            batches = {'b1': {'id': 'b1', 'groups': [{'id': 'g001', 'status': 'done'}]}}
            fake = _FakeStore(root, batches)
            gd = fake.group_dir('b1', 'g001'); gd.mkdir(parents=True)
            (gd / 'prepared.wav').write_bytes(b'a' * 100)
            with patch.object(maintenance, 'store', fake), \
                 patch.object(maintenance.config, 'UPLOADS_DIR', root / 'uploads'), \
                 patch.object(maintenance.config, 'DATA_DIR', root), \
                 patch.object(maintenance.pipeline, 'is_running', return_value=True):
                rec = maintenance.sweep()
            self.assertTrue((gd / 'prepared.wav').exists())
            self.assertEqual(rec['files'], 0)


class FinalizeCleanupTests(unittest.TestCase):
    def test_done_group_drops_prepared_wav_and_parts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            batches = {'b1': {'id': 'b1', 'source': str(root), 'stats': {},
                             'groups': [{'id': 'g001', 'status': 'done', 'stats': {},
                                         'representative': {'rel': 'a.wav', 'path': str(root / 'a.wav')}}]}}
            fake = _FakeStore(root, batches)
            gd = fake.group_dir('b1', 'g001'); gd.mkdir(parents=True)
            (gd / 'prepared.wav').write_bytes(b'a' * 100)
            (gd / 'asr_whisper.json.parts.json').write_text('{}')
            with patch.object(pipeline, 'store', fake):
                pipeline._export_and_cleanup_finished(batches['b1'])
            self.assertFalse((gd / 'prepared.wav').exists())
            self.assertFalse((gd / 'asr_whisper.json.parts.json').exists())


if __name__ == '__main__':
    unittest.main()
