import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app import asr_models, config, pipeline
from app.store import Store


class StoreSnapshotTests(unittest.TestCase):
    def test_get_shares_reference_but_snapshot_deepcopies(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(config, 'DATA_DIR', root), \
                 patch.object(config, 'BATCHES_DIR', root / 'batches'), \
                 patch.object(config, 'UPLOADS_DIR', root / 'uploads'):
                st = Store()
                b = st.new_batch('n', 'src')
                b['groups'] = [{'id': 'g1', 'status': 'pending'}]
                st.save(b)
                got = st.get(b['id'])
                self.assertIs(got, st.get(b['id']))  # get() intentionally shares the live object
                snap = st.snapshot(b['id'])
                self.assertIsNot(snap, got)
                snap['groups'][0]['status'] = 'done'
                self.assertEqual(st.get(b['id'])['groups'][0]['status'], 'pending')  # snapshot isolated
                self.assertIsNone(st.snapshot('nope'))


class DiscoverCacheTests(unittest.TestCase):
    def _settings(self, root):
        return {'custom_models_dir': str(root), 'qwen_asr_dir': '', 'whisper_model_path': '', 'qwen_aligner_dir': ''}

    def test_returns_copies_so_cache_is_not_mutated(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.pt').write_bytes(b'x' * 2048)
            asr_models.invalidate_discover_cache()
            s = self._settings(root)
            r1 = asr_models.discover_models(s)
            r1[0]['label'] = 'MUTATED'
            r2 = asr_models.discover_models(s)
            self.assertNotEqual(r2[0]['label'], 'MUTATED')

    def test_new_model_dir_invalidates_by_mtime(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.pt').write_bytes(b'x' * 2048)
            asr_models.invalidate_discover_cache()
            s = self._settings(root)
            n1 = sum(1 for m in asr_models.discover_models(s) if m.get('custom'))
            time.sleep(0.05)
            (root / 'b.pt').write_bytes(b'y' * 2048)
            n2 = sum(1 for m in asr_models.discover_models(s) if m.get('custom'))
            self.assertEqual(n1, 1)
            self.assertEqual(n2, 2)

    def test_invalidate_forces_rescan(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.pt').write_bytes(b'x' * 2048)
            asr_models.invalidate_discover_cache()
            s = self._settings(root)
            asr_models.discover_models(s)
            asr_models.invalidate_discover_cache()
            self.assertTrue(any(m.get('custom') for m in asr_models.discover_models(s)))


class FinalizeDoesNotExportTests(unittest.TestCase):
    def test_finalize_batch_counts_keeps_prepared_wav(self):
        class FakeStore:
            def __init__(self, root, batches):
                self.root = Path(root); self.batches = batches
            def list(self): return list(self.batches.values())
            def get(self, bid): return self.batches.get(bid)
            def batch_dir(self, bid): return self.root / 'batches' / bid
            def group_dir(self, bid, gid): return self.batch_dir(bid) / 'groups' / gid
            def save(self, batch): pass
            def log(self, bid, msg): pass
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            batches = {'b1': {'id': 'b1', 'source': str(root), 'stats': {}, 'groups': [
                {'id': 'g001', 'status': 'done', 'stats': {}, 'representative': {'rel': 'a.wav', 'path': str(root / 'a.wav')}}]}}
            fake = FakeStore(root, batches)
            gd = fake.group_dir('b1', 'g001'); gd.mkdir(parents=True)
            (gd / 'prepared.wav').write_bytes(b'a' * 10)
            with patch.object(pipeline, 'store', fake):
                pipeline._finalize_batch_counts(batches['b1'])
            self.assertTrue((gd / 'prepared.wav').exists())  # cleanup moved out of counting


if __name__ == '__main__':
    unittest.main()
