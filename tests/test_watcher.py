import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config, watcher


class _FakeStore:
    def __init__(self):
        self.created = []
    def new_batch(self, name, source, kind='path'):
        b = {'id': 'b%d' % len(self.created), 'name': name, 'source': source, 'kind': kind, 'groups': []}
        self.created.append(b)
        return b
    def save(self, b):
        pass


class WatcherTests(unittest.TestCase):
    def setUp(self):
        watcher._candidates.clear()
        watcher._ingested.clear()

    def test_stability_then_ingest_then_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d); f = wd / 'a.wav'; f.write_bytes(b'x' * 2048)
            s = {'watch_dir': str(wd), 'watch_stable_seconds': 5, 'watch_recursive': True, 'watch_auto_process': True}
            t0 = 1000.0
            self.assertEqual(watcher.scan_once(s, now=t0), [])
            self.assertEqual(watcher.scan_once(s, now=t0 + 3), [])
            ready = watcher.scan_once(s, now=t0 + 6)
            self.assertEqual(len(ready), 1)
            fake = _FakeStore(); submitted = []
            with patch.object(watcher, '_save_ingested', lambda: None), \
                 patch('app.store.store', fake), \
                 patch('app.pipeline.submit_scan', lambda bid, auto_process=False: submitted.append((bid, auto_process)) or True):
                bid = watcher.ingest(ready, s)
            self.assertEqual(bid, 'b0')
            self.assertEqual(submitted, [('b0', True)])
            self.assertEqual(fake.created[0]['file_paths'], ready)
            # already ingested -> not returned again
            self.assertEqual(watcher.scan_once(s, now=t0 + 20), [])

    def test_changing_file_resets_stability(self):
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d); f = wd / 'a.wav'; f.write_bytes(b'x' * 2048)
            s = {'watch_dir': str(wd), 'watch_stable_seconds': 5}
            t0 = 1000.0
            watcher.scan_once(s, now=t0)
            f.write_bytes(b'x' * 4096)  # still copying
            self.assertEqual(watcher.scan_once(s, now=t0 + 6), [])
            self.assertEqual(len(watcher.scan_once(s, now=t0 + 12)), 1)

    def test_non_recursive_skips_subdir(self):
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d); sub = wd / 'sub'; sub.mkdir()
            (sub / 'b.wav').write_bytes(b'x' * 2048)
            (wd / 'a.wav').write_bytes(b'x' * 2048)
            s = {'watch_dir': str(wd), 'watch_stable_seconds': 0, 'watch_recursive': False}
            ready = watcher.scan_once(s, now=1000.0)
            self.assertEqual([Path(p).name for p in ready], ['a.wav'])

    def test_never_ingest_own_data_dir(self):
        s = {'watch_dir': str(config.DATA_DIR), 'watch_stable_seconds': 0}
        self.assertEqual(watcher.scan_once(s, now=1000.0), [])


if __name__ == '__main__':
    unittest.main()
