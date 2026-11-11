import unittest

from score import remaining_fraction, score


class TimingScoreTests(unittest.TestCase):
    def test_expired_decision_cannot_rewrite_played_audio(self):
        event = {"id": "a", "keyword": "um", "start": 1, "end": 1.6}
        self.assertEqual(remaining_fraction(event, 1.8, .1), 0)
        self.assertAlmostEqual(remaining_fraction(event, 1.4, .1), .5)

    def test_misses_remain_in_denominator(self):
        events = [{"id": str(i), "keyword": "um", "start": i * 2, "end": i * 2 + .6} for i in range(3)]
        detections = [{"keyword": "um", "available_at": .3}]
        result = score(events, detections, 6, .1)
        self.assertEqual(result["long_label_events"], 3)
        self.assertEqual(result["long_events_with_half_remaining_optimistic"], 1)
        self.assertAlmostEqual(result["optimistic_long_event_fraction"], 1 / 3)

    def test_duplicates_do_not_inflate_coverage_and_future_events_do_not_match(self):
        events = [{"id": "a", "keyword": "um", "start": 1, "end": 2}]
        detections = [{"keyword": "um", "available_at": value} for value in (.9, 1.3, 1.4)]
        result = score(events, detections, 3, .1)
        self.assertEqual(result["matched_label_events"], 1)
        self.assertEqual(result["long_events_with_half_remaining_optimistic"], 1)
        self.assertEqual(result["unmatched_detections"], 1)
        self.assertFalse(result["semantic_safety_verified"])

    def test_custom_rules_without_occurrences_are_not_successes(self):
        events = [{"id": "a", "keyword": "okay", "start": 1, "end": 1.5}]
        result = score(events, [{"keyword": "okay", "available_at": 1.2}], 3, .1, ["okay", "absent"])
        self.assertEqual(result["custom_rule_count"], 2)
        self.assertEqual(result["custom_rules_with_more_than_half_viable_optimistic"], 1)
        self.assertFalse(result["custom_rules"][1]["more_than_half_viable"])


if __name__ == "__main__":
    unittest.main()
