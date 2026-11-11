import unittest

from disfluency_supervision import parse_disfluencies, usage_evidence


class DisfluencySupervisionTests(unittest.TestCase):
    def xml(self, body):
        return '<root xmlns:nite="http://nite.sourceforge.net/">' + body + '</root>'

    def annotation(self, identifier, kind, body):
        return (f'<dsfl nite:id="{identifier}"><nite:pointer role="dsfl-type" '
                f'href="dsfl-types.xml#id({kind})"/>{body}</dsfl>')

    def child(self, span):
        return f'<nite:child href="s.A.words.xml#{span}"/>'

    def parse(self, words, annotations):
        return parse_disfluencies(self.xml(words), self.xml(annotations),
                                  {'h': 'hesit', 'r': 'repeat', 'd': 'dm'}, 's.A.words.xml')

    def test_ranges_follow_document_order_and_noncontiguous_references_keep_gaps(self):
        words = ('<w nite:id="z">um</w><w nite:id="p" punc="true">,</w>'
                 '<w nite:id="a">uh</w><w nite:id="gap">meaningful</w><w nite:id="b">um</w>')
        result = self.parse(words, self.annotation('h1', 'h', self.child('id(z)..id(a)') + self.child('id(b)')))
        self.assertEqual(result[0]['direct_word_ids'], ['z', 'a', 'b'])
        self.assertEqual(result[0]['direct_nonword_ids'], ['p'])

    def test_nested_repair_is_not_assigned_to_hesitation_word(self):
        annotations = self.annotation('r1', 'r', self.annotation('h1', 'h', self.child('id(w)')))
        result = self.parse('<w nite:id="w">um</w>', annotations)
        self.assertEqual(result[0]['direct_word_ids'], [])
        self.assertEqual(result[0]['nested_annotation_ids'], ['h1'])
        self.assertEqual(result[1]['direct_word_ids'], ['w'])
        self.assertEqual(result[1]['kind'], 'hesit')

    def test_unresolved_cross_file_reversed_and_duplicate_references_fail(self):
        words = '<w nite:id="x">um</w><w nite:id="y">uh</w>'
        bodies = [self.child('id(missing)'), self.child('id(y)..id(x)'),
                  self.child('id(x)').replace('s.A', 's.B'), self.child('id(x)') * 2]
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.parse(words, self.annotation('h1', 'h', body))
        with self.assertRaises(ValueError):
            self.parse(words, self.annotation('h1', 'unknown', self.child('id(x)')))

    def test_publisher_usage_does_not_certify_boundaries_or_admit_training(self):
        word = dict(text='um', truncated=False, dialogue_type='inf')
        hesitation = [dict(id='h1', kind='hesit')]
        evidence = usage_evidence(word, hesitation)
        self.assertEqual(evidence['usage_evidence'], 'publisher_hesitation_default_target')
        self.assertFalse(evidence['project_boundary_reviewed'])
        self.assertFalse(evidence['training_admitted'])
        self.assertFalse(evidence['audible_overlap_reviewed'])
        self.assertEqual(usage_evidence(dict(word, dialogue_type='bck'), hesitation)['usage_evidence'],
                         'conflicting_publisher_usage')
        self.assertEqual(usage_evidence(word, hesitation + [dict(id='d1', kind='dm')])['usage_evidence'],
                         'conflicting_publisher_usage')
        self.assertEqual(usage_evidence(dict(word, text='well'), hesitation)['usage_evidence'],
                         'other_or_nondefault_disfluency')
        self.assertEqual(usage_evidence(word, [])['usage_evidence'], 'other_or_nondefault_disfluency')


if __name__ == '__main__':
    unittest.main()
