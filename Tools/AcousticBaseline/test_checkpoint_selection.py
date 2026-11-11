import importlib.util
import unittest

if importlib.util.find_spec("transformers") is None:
    raise unittest.SkipTest("Install requirements-pretrained.txt for this experiment")

from evaluate_pretrained_checkpoints import summarize


def candidate(epoch, loss, clean, normal_runs, normal_seconds=0):
    return {"epoch":epoch,"development_loss":loss,"report":{"threshold_results":[{
        "threshold":.9,"long_label_events":100,"events_with_half_attenuated":clean,
        "provisionally_clean_effective_events":clean,
        "normal_speech_overlap_runs_per_hour":normal_runs,
        "normal_speech_attenuated_seconds":normal_seconds}]}}


class EventSelectionTests(unittest.TestCase):
    def test_silence_and_unsafe_high_coverage_both_fail(self):
        result = summarize([candidate(1,.1,0,0),candidate(2,.2,95,2)],.7,1)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["jointly_eligible_count"],0)

    def test_event_coverage_can_select_a_higher_cross_entropy_checkpoint(self):
        result = summarize([candidate(1,.1,69,0),candidate(2,.3,80,.5)],.7,1)
        self.assertEqual(result["selected"]["epoch"],2)

    def test_equal_coverage_prefers_less_attenuated_normal_speech(self):
        result = summarize([candidate(1,.1,80,.5,.4),candidate(2,.3,80,.5,.1)],.7,1)
        self.assertEqual(result["selected"]["epoch"],2)

    def test_frontier_keeps_risk_coverage_tradeoffs_and_removes_dominated_points(self):
        result = summarize([candidate(1,.1,40,1),candidate(2,.2,80,4),
                            candidate(3,.3,60,5)],.7,1)
        self.assertEqual([p["epoch"] for p in result["frontier"]],[1,2])
        self.assertIsNone(result["selected"])


if __name__ == "__main__":
    unittest.main()
