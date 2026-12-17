import unittest
from unittest.mock import patch

from app import pipeline


class _FakeStore:
    def __init__(self, batches):
        self.batches = batches
        self.saved = []
        self.logs = []

    def list(self):
        return list(self.batches.values())

    def save(self, batch):
        self.saved.append(batch['id'])

    def log(self, bid, message):
        self.logs.append((bid, message))


class InterruptedBatchRecoveryTests(unittest.TestCase):
    def test_marks_stale_processing_and_queued_batches_as_resumable_partial(self):
        batches = {
            'p': {'id': 'p', 'status': 'processing',
                  'progress': {'phase': 'asr:whisper', 'done': 24, 'total': 100, 'message': 'whisper 识别中… 24%'}},
            'q': {'id': 'q', 'status': 'queued', 'progress': {'phase': 'queued', 'done': 0, 'total': 0}},
            'd': {'id': 'd', 'status': 'done', 'progress': {'phase': 'done', 'done': 1, 'total': 1}},
            'r': {'id': 'r', 'status': 'processing'},  # actually running in this process -> keep
        }
        fake = _FakeStore(batches)
        with patch.object(pipeline, 'store', fake), patch.object(pipeline, '_running', {'r'}):
            changed = pipeline.recover_interrupted()
        self.assertEqual(set(changed), {'p', 'q'})
        self.assertEqual(batches['p']['status'], 'partial')
        self.assertIn('上次处理被中断', batches['p']['notice'])
        self.assertEqual(batches['p']['progress']['phase'], 'interrupted')
        self.assertEqual(batches['p']['progress']['done'], 0)
        self.assertEqual(batches['p']['progress']['total'], 0)
        self.assertIn('asr:whisper', fake.logs[0][1])
        self.assertEqual(batches['q']['status'], 'partial')
        self.assertIn('上次处理被中断', batches['q']['notice'])
        self.assertEqual(batches['d']['status'], 'done')
        self.assertEqual(batches['r']['status'], 'processing')
        self.assertEqual(set(fake.saved), {'p', 'q'})

    def test_nothing_to_recover_returns_empty(self):
        fake = _FakeStore({'d': {'id': 'd', 'status': 'done'}, 'r': {'id': 'r', 'status': 'ready'}})
        with patch.object(pipeline, 'store', fake), patch.object(pipeline, '_running', set()):
            self.assertEqual(pipeline.recover_interrupted(), [])
        self.assertEqual(fake.saved, [])


if __name__ == '__main__':
    unittest.main()
