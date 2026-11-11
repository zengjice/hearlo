import io
import unittest
from zipfile import ZipFile

import numpy as np
from prepare import labels_from_words


def archive_with_words(words):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for speaker in "ABCD":
            content = words.get(speaker, "") if isinstance(words, dict) else words if speaker == "A" else ""
            archive.writestr(f"words/test.{speaker}.words.xml",
                             '<root xmlns:nite="http://nite.sourceforge.net/">' + content + '</root>')
    return ZipFile(data)


class LabelTests(unittest.TestCase):
    def test_same_speaker_normal_overlap_is_not_a_filler_positive(self):
        words = ('<w nite:id="filler" starttime="0.1" endtime="0.5">um</w>'
                 '<w nite:id="normal" starttime="0.4" endtime="0.7">yes</w>')
        with archive_with_words(words) as source:
            labels, normal, events, bounds, warnings, uncertain = labels_from_words(source, "test", 100)
        self.assertTrue(np.all(labels[10:40] == 2))
        self.assertTrue(np.all(labels[40:50] == 1))
        self.assertTrue(np.all(labels[50:70] == 0))
        self.assertFalse(np.any((labels >= 2) & normal))
        self.assertTrue(np.all(normal[40:70]))
        self.assertFalse(np.any(uncertain))
        self.assertEqual(bounds, (10, 70))
        self.assertEqual(warnings, [])
        self.assertEqual([(e['id'], e['start'], e['end']) for e in events], [('filler', .1, .5)])

    def test_adjacent_words_sharing_one_frame_keep_that_frame_protected(self):
        words = ('<w nite:id="normal" starttime="0.1" endtime="0.315">yes</w>'
                 '<w nite:id="filler" starttime="0.315" endtime="0.7">uh</w>')
        with archive_with_words(words) as source:
            labels, normal, events, _, _, _ = labels_from_words(source, "test", 100)
        self.assertEqual(labels[31], 1)
        self.assertTrue(normal[31])
        self.assertTrue(np.all(labels[32:70] == 3))
        self.assertFalse(np.any((labels >= 2) & normal))
        self.assertEqual((events[0]['start'], events[0]['end']), (.315, .7))

    def test_timed_nonlexical_word_is_quarantined_with_other_speakers_protected(self):
        words = {
            'A': '<w nite:id="placeholder" starttime="0" endtime="0.712">..</w>',
            'B': '<w nite:id="normal" starttime="0.1" endtime="0.3">hello</w>',
            'C': '<w nite:id="filler" starttime="0.5" endtime="0.9">um</w>'}
        with archive_with_words(words) as source:
            labels, normal, events, _, warnings, uncertain = labels_from_words(source, "test", 100)
        self.assertTrue(np.all(labels[:72] == -100))
        self.assertTrue(np.all(labels[72:90] == 2))
        expected_normal = np.zeros(100, dtype=bool)
        expected_normal[10:30] = True
        np.testing.assert_array_equal(normal, expected_normal)
        self.assertTrue(np.all(uncertain[:72]))
        self.assertFalse(np.any(uncertain[72:]))
        self.assertEqual([event['id'] for event in events], ['filler'])
        self.assertEqual((events[0]['start'], events[0]['end']), (.5, .9))
        self.assertEqual(warnings[0]['reason'], 'nonlexical_word_interval_quarantined')
        self.assertEqual(warnings[0]['exclude_interval_seconds'], [0, .712])

    def test_lexical_tokens_with_punctuation_or_digits_remain_normal(self):
        words = ('<w nite:id="ack" starttime="0.1" endtime="0.3">mm-hmm</w>'
                 '<w nite:id="number" starttime="0.3" endtime="0.5">42</w>'
                 '<w nite:id="word" starttime="0.5" endtime="0.7">can\'t</w>'
                 '<w nite:id="punctuation" starttime="0.7" endtime="0.8" punc="true">.</w>')
        with archive_with_words(words) as source:
            labels, normal, events, _, warnings, uncertain = labels_from_words(source, "test", 100)
        self.assertTrue(np.all(labels[10:70] == 0))
        self.assertTrue(np.all(normal[10:70]))
        self.assertFalse(np.any(normal[70:]))
        self.assertFalse(np.any(uncertain))
        self.assertEqual(events, [])
        self.assertEqual(warnings, [])

    def test_truncated_target_is_not_a_confirmed_positive_or_silence(self):
        words = ('<w nite:id="normal" starttime="0.1" endtime="0.3">hello</w>'
                 '<w nite:id="fragment" starttime="0.3" endtime="0.8" trunc="true">er</w>')
        with archive_with_words(words) as source:
            labels, _, events, _, warnings, _ = labels_from_words(source, "test", 100)
        np.testing.assert_array_equal(labels[30:80], np.full(50, -100))
        self.assertTrue(events[0]['truncated'])
        self.assertEqual(warnings[0]['reason'], 'truncated_target_requires_usage_review')

    def test_untimed_tail_is_ignored_without_invented_boundaries(self):
        words = ('<w nite:id="normal" starttime="0.1" endtime="0.3">hello</w>'
                 '<w nite:id="filler" starttime="0.3" endtime="0.8">um</w>'
                 '<w nite:id="unknown">uh</w>')
        with archive_with_words(words) as source:
            labels, normal, events, bounds, warnings, _ = labels_from_words(source, "test", 100)
        np.testing.assert_array_equal(labels[80:], np.full(20, -100))
        self.assertEqual([event['id'] for event in events], ['filler'])
        self.assertEqual(warnings[0]['word_ids'], ['unknown'])
        self.assertEqual(bounds, (10, 80))
        self.assertTrue(np.all(normal[10:30]))

    def test_missing_interior_or_initial_times_require_review(self):
        timed = '<w nite:id="known" starttime="0.5" endtime="0.8">yes</w>'
        missing = '<w nite:id="unknown">um</w>'
        for words in [missing + timed, timed + missing + timed]:
            with archive_with_words(words) as source, self.assertRaises(ValueError):
                labels_from_words(source, "test", 100)

    def test_nonword_overlap_is_uncertain_without_dropping_target_events(self):
        words = {
            'A': '<w nite:id="filler" starttime="0.2" endtime="0.8">um</w>'
                 '<disfmarker nite:id="break" starttime="0.3" endtime="0.35"/>',
            'B': '<vocalsound nite:id="laugh" starttime="0.4" endtime="0.6" type="laugh"/>'
                 '<gap nite:id="unclear" starttime="0.65" endtime="0.7"/>'
                 '<vocalsound nite:id="point" starttime="0.72" endtime="0.72" type="other"/>'}
        with archive_with_words(words) as source:
            labels, normal, events, _, _, uncertain = labels_from_words(source, "test", 100)
        expected = np.zeros(100, dtype=bool)
        expected[40:60] = expected[65:70] = True
        np.testing.assert_array_equal(uncertain, expected)
        np.testing.assert_array_equal(labels[expected], np.ones(25))
        self.assertTrue(np.all(labels[20:80][~expected[20:80]] == 2))
        self.assertFalse(np.any(normal))
        self.assertEqual([event['id'] for event in events], ['filler'])

    def test_invalid_nonword_timing_requires_review(self):
        for tag in ['<gap nite:id="bad"/>',
                    '<vocalsound nite:id="bad" starttime="nan" endtime="0.5"/>',
                    '<gap nite:id="bad" starttime="0.2" endtime="inf"/>']:
            with archive_with_words(tag) as source, self.assertRaises(ValueError):
                labels_from_words(source, "test", 100)

    def test_reversed_nonword_interval_is_quarantined_without_corrected_boundary_claim(self):
        words = {'A': '<w nite:id="filler" starttime="0.1" endtime="0.9">um</w>',
                 'B': '<vocalsound nite:id="bad" starttime="0.8" endtime="0.2" type="cough"/>'}
        with archive_with_words(words) as source:
            labels, _, events, _, warnings, uncertain = labels_from_words(source, "test", 100)
        np.testing.assert_array_equal(labels[20:80], np.full(60, -100))
        self.assertTrue(np.all(uncertain[20:80]))
        self.assertTrue(np.all(labels[10:20] == 2))
        self.assertTrue(np.all(labels[80:90] == 2))
        self.assertEqual((events[0]['start'], events[0]['end']), (.1, .9))
        self.assertEqual(warnings[0]['original_interval_seconds'], [.8, .2])
        self.assertEqual(warnings[0]['exclude_interval_seconds'], [.2, .8])


if __name__ == '__main__':
    unittest.main()
