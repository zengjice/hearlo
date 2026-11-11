import unittest

from review_schema import IMMUTABLE_FIELDS, REVIEW_FIELDS, immutable_digest, validate_reviews


def row():
    value = {key: "" for key in IMMUTABLE_FIELDS + REVIEW_FIELDS}
    value.update(candidate_id="recording.1.0", recording="recording", speaker="SPK1", character="呃",
                 clip_start="80", clip_end="85", utterance_start="81", utterance_end="84")
    return value


class ReviewTests(unittest.TestCase):
    def test_blank_is_pending_and_uncertain_is_not_a_training_positive(self):
        candidate = row()
        reviewed, pending = validate_reviews([candidate])
        self.assertEqual(reviewed, [])
        self.assertEqual(pending, [candidate['candidate_id']])
        candidate.update(reviewed_usage="uncertain", overlap="uncertain", reviewer="reviewer-a")
        reviewed, pending = validate_reviews([candidate])
        self.assertFalse(reviewed[0]['isolated_filler_training_candidate'])
        self.assertIsNone(reviewed[0]['start'])
        self.assertEqual(pending, [])

    def test_review_requires_bounded_original_coordinates_and_identity(self):
        candidate = row()
        candidate.update(reviewed_usage="filler", reviewed_start="81.5", reviewed_end="82", overlap="no", reviewer="reviewer-a")
        self.assertTrue(validate_reviews([candidate])[0][0]['isolated_filler_training_candidate'])
        for start, end in [('1.5', '2'), ('nan', '82'), ('81.5', 'inf'), ('82', '81.5'), ('81.5', '')]:
            invalid = {**candidate, 'reviewed_start': start, 'reviewed_end': end}
            with self.assertRaises(ValueError):
                validate_reviews([invalid])
        with self.assertRaises(ValueError):
            validate_reviews([{**candidate, 'reviewer': ''}])
        with self.assertRaises(ValueError):
            validate_reviews([candidate, candidate])
        candidate['overlap'] = 'yes'
        self.assertFalse(validate_reviews([candidate])[0][0]['isolated_filler_training_candidate'])
        candidate.update(overlap='no', character='')
        self.assertFalse(validate_reviews([candidate])[0][0]['isolated_filler_training_candidate'])

    def test_template_digest_ignores_reviews_but_detects_source_edits(self):
        candidate = row()
        frozen = immutable_digest([candidate])
        candidate.update(reviewed_usage='semantic', reviewed_start='81.5', reviewed_end='82', overlap='no', reviewer='reviewer-a')
        self.assertEqual(immutable_digest([candidate]), frozen)
        self.assertFalse(validate_reviews([candidate])[0][0]['isolated_filler_training_candidate'])
        candidate['utterance_start'] = '0'
        self.assertNotEqual(immutable_digest([candidate]), frozen)


if __name__ == '__main__':
    unittest.main()
