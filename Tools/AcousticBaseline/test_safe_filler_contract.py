import unittest

from safe_filler_contract import IGNORE, KEEP, SAFE_FILLER, policy_allows, safe_filler_label


def record(**changes):
    return {'listened': True, 'selected_samples': [100, 500],
            'source_samples': [10100, 10500], 'usage': 'filler', 'overlap': 'no',
            'scope': 'target_sound', 'sound_identity': 'e', **changes}


class SafeFillerContractTests(unittest.TestCase):
    def test_sound_identity_cannot_change_confirmed_filler_usage(self):
        for sound in ('e', 'en', 'um', 'uh', 'unknown', None):
            with self.subTest(sound=sound):
                self.assertEqual(safe_filler_label(record(sound_identity=sound))[0], SAFE_FILLER)

    def test_en_filler_and_en_reply_have_different_usage(self):
        self.assertEqual(safe_filler_label(record(sound_identity='en'))[0], SAFE_FILLER)
        self.assertEqual(safe_filler_label(record(sound_identity='en', usage='backchannel'))[0], KEEP)

    def test_meaningful_word_is_protected_regardless_of_sound(self):
        self.assertEqual(safe_filler_label(record(usage='semantic', scope='semantic_word'))[0], KEEP)

    def test_overlap_is_protected_even_when_usage_is_filler(self):
        self.assertEqual(safe_filler_label(record(overlap='yes'))[0], KEEP)

    def test_uncertainty_is_masked_rather_than_a_negative_label(self):
        for change in ({'overlap': 'uncertain'}, {'usage': 'uncertain'},
                       {'scope': 'uncertain'}, {'selected_samples': None}, {'listened': False}):
            with self.subTest(change=change):
                self.assertEqual(safe_filler_label(record(**change))[0], IGNORE)
        self.assertEqual(safe_filler_label(None)[0], IGNORE)

    def test_broken_source_binding_fails(self):
        for samples in ([1, 1], [2, 1], [-1, 3], [0.0, 400], [100, 501]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                safe_filler_label(record(selected_samples=samples))

    def test_policy_cannot_turn_keep_or_uncertainty_into_a_target(self):
        for label in (KEEP, IGNORE):
            self.assertFalse(policy_allows(label, 'e'))
            self.assertFalse(policy_allows(label, 'en', enabled_sounds={'en'}))

    def test_all_filler_policy_needs_no_phonetic_classification(self):
        self.assertTrue(policy_allows(SAFE_FILLER))

    def test_restricted_policy_preserves_disabled_or_unknown_sound(self):
        self.assertFalse(policy_allows(SAFE_FILLER, 'en', enabled_sounds={'e'}))
        self.assertFalse(policy_allows(SAFE_FILLER, enabled_sounds={'e'}))
        self.assertFalse(policy_allows(SAFE_FILLER, 'e', enabled_sounds=set()))
        self.assertTrue(policy_allows(SAFE_FILLER, 'e', enabled_sounds={'e'}))
        self.assertTrue(policy_allows(SAFE_FILLER, 'en', enabled_sounds={'e', 'en'}))

    def test_policy_rejects_unsupported_semantic_decision(self):
        with self.assertRaises(ValueError):
            policy_allows(2)


if __name__ == '__main__':
    unittest.main()
