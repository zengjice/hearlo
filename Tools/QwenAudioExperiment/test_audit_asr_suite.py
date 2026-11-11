import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import audit_asr_suite as audit
from audit_asr_suite import arrival_diagnostics, check_english_word_boundaries
from test_asr_suite import observed, sentence


class AuditTests(unittest.TestCase):
    def test_subword_cannot_pass_as_standalone_filler(self):
        value = sentence(text="um")
        value["text"] = "umbrella"
        with self.assertRaisesRegex(ValueError, "subword"):
            check_english_word_boundaries({"events": [observed(value)]})
        filtered, rejected = audit.whole_word_sentence(value)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(filtered["words"], [])
        value["text"] = "um, yes"
        self.assertEqual(check_english_word_boundaries({"events": [observed(value)]}), 1)

    def test_arrival_upper_bound_excludes_eof_and_preserves_missing_stability(self):
        reference = {"reference_not_gold": {"words": [{"id": "a", "text": "um", "start": .2,
            "end": .8, "kind": "filler_word_candidate", "truncated": False, "partial_word_at_clip_edge": False}]}}
        early = observed(sentence(200, 400, final=False), at=.4)
        after_eof = observed(sentence(200, 800), at=.9, eof=True)
        result = arrival_diagnostics({"events": [early, after_eof]}, reference, 16000)[0]
        self.assertEqual(result["first_candidate_s"], .4)
        self.assertIsNone(result["first_stable_s"])
        self.assertTrue(result["optimistic_half_remaining_at_first"])
        late = observed(sentence(200, 800), at=1.1, frames=16000)
        result = arrival_diagnostics({"events": [late]}, reference, 16000)[0]
        self.assertFalse(result["optimistic_half_remaining_at_first"])

    def test_provisional_action_only_changes_unplayed_tail(self):
        core = audit.a.e.renderer.load_core(audit.a.e.renderer.CORE)
        source = np.full(2400, 16000, dtype="<i2")
        job = {"id": "fixture", "frames": 2400}
        result = {"events": [observed(sentence(0, 100, final=False), at=.12, frames=1920),
                             observed(sentence(100, 140), at=.16, eof=True, frames=2400)]}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch.object(audit, "OUTPUT", folder), patch.object(audit.a.e, "source_pcm", return_value=source):
                gain, row = audit.provisional_gain(result, job, core, folder, "fixture")
            self.assertEqual(len(row["commands"]), 1)
            self.assertTrue(np.all(gain[:320] == 1))
            self.assertLess(float(gain[800]), .2)
            self.assertTrue(np.all(gain[1600:] == 1))
            subword = sentence(0, 100, final=False)
            subword["text"] = "umbrella"
            with patch.object(audit, "OUTPUT", folder), patch.object(audit.a.e, "source_pcm", return_value=source):
                gain, row = audit.provisional_gain({"events": [observed(subword, at=.12, frames=1920)]},
                                                  job, core, folder, "subword")
            self.assertEqual(row["commands"], [])
            self.assertEqual(row["changed_samples"], 0)


if __name__ == "__main__":
    unittest.main()
