import unittest
from unittest.mock import patch

from app import config, pipeline


class _FakeStore:
    def __init__(self, batches):
        self.batches = batches
        self.saved = []
        self.logs = []

    def list(self):
        return list(self.batches.values())

    def get(self, bid):
        return self.batches.get(bid)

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

    def test_recovers_interrupted_scan_and_upload_states(self):
        batches = {
            's': {'id': 's', 'status': 'scanning', 'progress': {'phase': 'dedupe', 'done': 1, 'total': 3}},
            'qs': {'id': 'qs', 'status': 'queued_scan'},
            'u': {'id': 'u', 'status': 'uploading'},
            'ready': {'id': 'ready', 'status': 'ready'},
        }
        fake = _FakeStore(batches)
        with patch.object(pipeline, 'store', fake), patch.object(pipeline, '_running', set()):
            changed = pipeline.recover_interrupted()
        self.assertEqual(set(changed), {'s', 'qs', 'u'})
        for k in ('s', 'qs', 'u'):
            self.assertEqual(batches[k]['status'], 'partial')
            self.assertIn('上次处理被中断', batches[k]['notice'])
            self.assertEqual(batches[k]['progress']['phase'], 'interrupted')
        self.assertEqual(batches['ready']['status'], 'ready')

    def test_request_cancel_only_when_running(self):
        with patch.object(pipeline, '_running', set()), patch.object(pipeline, '_cancel_events', {}):
            self.assertFalse(pipeline.request_cancel('x'))
            self.assertTrue(pipeline._claim('x'))
            self.assertFalse(pipeline._cancel_events['x'].is_set())
            self.assertTrue(pipeline.request_cancel('x'))
            self.assertTrue(pipeline._cancel_events['x'].is_set())
            pipeline._release('x')
            self.assertFalse(pipeline.request_cancel('x'))

    def test_manual_ended_overrides_final_status(self):
        batch = {'id': 'b', 'manual_ended': True,
                 'groups': [{'id': 'g001', 'status': 'done'}, {'id': 'g002', 'status': 'failed'}],
                 'stats': {}}
        pipeline._finalize_batch_counts(batch)
        self.assertEqual(batch['status'], 'ended')
        batch2 = {'id': 'b2', 'groups': [{'id': 'g001', 'status': 'done'}], 'stats': {}}
        pipeline._finalize_batch_counts(batch2)
        self.assertEqual(batch2['status'], 'done')

    def test_resuming_an_ended_batch_clears_manual_ended(self):
        # Clicking \"继续处理\" on an ended batch must start a fresh normal run;
        # otherwise manual_ended would force the final status back to 'ended'.
        batch = {'id': 'ended1', 'status': 'ended', 'manual_ended': True, 'groups': [], 'stats': {}, 'options': {}}
        fake = _FakeStore({'ended1': batch})
        with patch.object(pipeline, 'store', fake), \
                patch.object(pipeline, '_running', set()), \
                patch.object(pipeline, '_cancel_events', {}), \
                patch.object(pipeline.config, 'load_settings', return_value=dict(config.DEFAULT_SETTINGS)), \
                patch.object(pipeline.config, 'get_batch_options', return_value=config.normalize_batch_options({})):
            pipeline._process_batch('ended1')
        self.assertFalse(batch.get('manual_ended'))
        self.assertEqual(batch['status'], 'failed')  # no groups, but manual_ended was reset


if __name__ == '__main__':
    unittest.main()
