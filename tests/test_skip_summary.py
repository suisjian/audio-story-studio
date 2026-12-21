import unittest

from app import pipeline


class ConsumeSummarySkipsTests(unittest.TestCase):
    def test_flagged_group_is_skipped_and_flag_cleared(self):
        g = {'status': 'failed', 'error': '总结失败', 'stages': {'translate': 'done'}, 'skip_summary': True}
        n = pipeline._consume_summary_skips([g])
        self.assertEqual(n, 1)
        self.assertEqual(g['stages']['summary'], 'skipped')
        self.assertNotIn('skip_summary', g)
        self.assertEqual(g['status'], 'pending')
        self.assertIsNone(g['error'])

    def test_unflagged_group_untouched(self):
        g = {'status': 'pending', 'stages': {'trust': 'x'}}
        n = pipeline._consume_summary_skips([g])
        self.assertEqual(n, 0)
        self.assertNotIn('summary', g['stages'])


if __name__ == '__main__':
    unittest.main()
