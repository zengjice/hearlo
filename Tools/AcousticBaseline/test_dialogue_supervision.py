import unittest

import numpy as np

from dialogue_supervision import make_masks, map_word_acts


class DialogueSupervisionTests(unittest.TestCase):
    def xml(self, body):
        return '<root xmlns:nite="http://nite.sourceforge.net/">' + body + '</root>'

    def act(self, span, identifier='a', kind='bck'):
        return (f'<dact nite:id="{identifier}"><nite:pointer role="da-aspect" href="da-types.xml#id({kind})"/>'
                f'<nite:child href="s.A.words.xml#{span}"/></dact>')

    def test_spans_use_document_order_and_include_both_endpoints(self):
        words = self.xml('<w nite:id="last">mm</w><w nite:id="punct" punc="true">,</w>'
                         '<vocalsound nite:id="noise"/><w nite:id="first">yeah</w><w nite:id="only">um</w>')
        acts = self.xml(self.act('id(last)..id(first)') + self.act('id(only)', 'b', 'stl'))
        result = map_word_acts(words, acts, {'bck': 'bck', 'stl': 'stl'}, 's.A.words.xml')
        self.assertEqual([(w['id'], w['dialogue_type']) for w in result],
                         [('last', 'bck'), ('first', 'bck'), ('only', 'stl')])

    def test_missing_act_is_reported_without_inventing_a_label(self):
        result = map_word_acts(self.xml('<w nite:id="w">mm</w>'), self.xml(''), {'bck': 'bck'}, 's.A.words.xml')
        self.assertIsNone(result[0]['dialogue_type'])

    def test_uncategorized_act_keeps_its_reference_without_inventing_a_type(self):
        acts = self.xml('<dact nite:id="a"><nite:child href="s.A.words.xml#id(w)"/></dact>')
        result = map_word_acts(self.xml('<w nite:id="w">mm</w>'), acts, {'bck': 'bck'}, 's.A.words.xml')
        self.assertIsNone(result[0]['dialogue_type'])
        self.assertEqual(result[0]['dialogue_act_id'], 'a')

    def test_invalid_references_fail(self):
        words = self.xml('<w nite:id="x">mm</w><w nite:id="y">yeah</w>')
        cases = [self.act('id(missing)'), self.act('id(y)..id(x)'),
                 self.act('id(x)').replace('s.A.words.xml', 's.B.words.xml'),
                 self.act('id(x)', kind='unknown'), self.act('id(x)') + self.act('id(x)', 'b')]
        for acts in cases:
            with self.subTest(acts=acts), self.assertRaises(ValueError):
                map_word_acts(words, self.xml(acts), {'bck': 'bck'}, 's.A.words.xml')

    def word(self, identifier, start, end, kind='bck', speaker='A', text='mm', truncated=False):
        return {'id': identifier, 'start': start, 'end': end, 'dialogue_type': kind,
                'speaker': speaker, 'text': text, 'truncated': truncated}

    def test_mask_does_not_fill_gaps_between_words(self):
        words = [self.word('x', .1, .2), self.word('y', .3, .4)]
        masks = make_masks(words, np.zeros(50, dtype=int), np.ones(50, dtype=bool), np.zeros(50, dtype=bool))
        expected = np.zeros(50, dtype=bool)
        expected[10:20] = expected[30:40] = True
        np.testing.assert_array_equal(masks['eligible_backchannel_mask'], expected)
        self.assertEqual([w['eligible_backchannel_frames'] for w in words], [10, 10])

    def test_eligible_masks_preserve_all_base_actions_and_safety_exclusions(self):
        labels = np.zeros(100, dtype=int)
        labels[10:20] = 2
        labels[20:30] = -100
        labels[30:40] = 1
        normal, uncertain = np.ones(100, dtype=bool), np.zeros(100, dtype=bool)
        normal[40:50] = False
        uncertain[50:60] = True
        before = [a.copy() for a in [labels, normal, uncertain]]
        words = [self.word('response', 0, 1), self.word('other_person', .6, .7, speaker='B'),
                 self.word('same_person_other_act', .7, .8, kind='inf')]
        masks = make_masks(words, labels, normal, uncertain)
        expected = np.zeros(100, dtype=bool)
        expected[:10] = expected[80:] = True
        np.testing.assert_array_equal(masks['eligible_backchannel_mask'], expected)
        self.assertEqual(masks['backchannel_filler_conflict_mask'].sum(), 10)
        for old, current in zip(before, [labels, normal, uncertain]):
            np.testing.assert_array_equal(old, current)

    def test_unusable_timings_and_truncation_do_not_create_supervision(self):
        words = [self.word('untimed', None, None), self.word('zero', .1, .1),
                 self.word('placeholder', .2, .3, text='..'), self.word('truncated', .3, .4, truncated=True)]
        masks = make_masks(words, np.zeros(50, dtype=int), np.ones(50, dtype=bool), np.zeros(50, dtype=bool))
        self.assertFalse(masks['eligible_backchannel_mask'].any())
        for start, end in [(float('nan'), 1), (.2, .1), (0, float('inf'))]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                make_masks([self.word('invalid', start, end)], np.zeros(50), np.ones(50, bool), np.zeros(50, bool))


if __name__ == '__main__':
    unittest.main()
