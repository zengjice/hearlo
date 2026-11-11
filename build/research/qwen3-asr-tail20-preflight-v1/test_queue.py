"""Scheduler simulation regression tests; no real clocks, model or audio."""
import unittest
from queue_counterfactual import latest_only


class QueueTests(unittest.TestCase):
    def test_fast_compute_keeps_all_source_requests(self):
        rows = [{'end': i * 1280, 'compute_seconds': .04} for i in range(1, 11)]
        output = latest_only(rows)
        self.assertEqual([r['end'] for r in output], [r['end'] for r in rows])
        self.assertTrue(all(abs(r['available_at'] - (r['end'] / 16000 + .04)) < 1e-9 for r in output))

    def test_slow_compute_drops_unstarted_old_request(self):
        rows = [{'end': i * 1280, 'compute_seconds': .20} for i in range(1, 5)]
        output = latest_only(rows)
        self.assertEqual([r['end'] for r in output], [1280, 3840, 5120])
        self.assertTrue(all(r['start'] >= r['end'] / 16000 for r in output))


if __name__ == '__main__':
    unittest.main()
