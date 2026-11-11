import copy
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from import_adjusted_boundary_feedback import validate_feedback, validate_payload
from quality_review import digest

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / 'build/review/chinese-boundary-review-v2'


class AdjustedBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = json.loads((REVIEW / 'package.json').read_text())
        cls.sha = digest(REVIEW / 'package.json')

    def exports(self, entries_list):
        command = ['node', '-e', '''const fs=require('fs'),{buildFeedback}=require(process.argv[1]);
const input=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(input.entries.map(e=>buildFeedback(input.data,e,'synthetic-test',true))));''', str(REVIEW / 'feedback.js')]
        return json.loads(subprocess.check_output(command, text=True, input=json.dumps(dict(
            data=dict(package=self.package, package_sha256=self.sha), entries=entries_list))))

    def export(self, identity='16', **kwargs):
        item = next(r for r in self.package['items'] if r['item_id'] == identity)
        entry = dict(selected_samples=item['initial_samples'].copy(), complete='yes', extra_words='no', residual='no')
        if identity == '16':
            entry['selected_samples'][1] += 320
        entry.update(kwargs)
        return self.exports([{identity:entry}])[0]

    def check(self, feedback):
        return validate_payload(feedback, self.package, self.sha)

    def test_corrected_boundary_and_provenance(self):
        row = self.check(self.export())['updates'][0]
        self.assertEqual(row['boundary_samples'], [48000, 66240])
        self.assertEqual(row['source_boundary_samples'], [17687040, 17705280])
        self.assertTrue(row['requires_crosscheck'])
        self.assertFalse(row['crosscheck_verified'])
        self.assertEqual(row['previous_feedback']['notes'], '目标前没有残留，但是目标后有点残留')

    def test_whole_word_remains_distinct_from_old_character(self):
        row = self.check(self.export('15'))['updates'][0]
        self.assertEqual((row['target_text'], row['target_scope']), ('余额', 'semantic_word'))
        self.assertEqual(row['boundary_samples'], [140160, 146560])
        self.assertTrue(row['requires_crosscheck'])

    def test_unchanged_rejected_candidate_cannot_pass(self):
        row = self.check(self.export(selected_samples=[48000, 65920]))['updates'][0]
        self.assertEqual(row['status'], 'needs_review')
        self.assertIsNone(row['boundary_samples'])

    def test_all_answer_combinations_and_conflicts_match_browser(self):
        entries = []
        for values in itertools.product([None, 'yes', 'no', 'uncertain'], repeat=3):
            for conflict in [False, True]:
                entry = dict(zip(['complete', 'extra_words', 'residual'], values))
                entry.update(selected_samples=[140160, 144000], conflict=conflict, notes='synthetic')
                entries.append({'05':entry})
        for feedback in self.exports(entries):
            row = self.check(feedback)['updates'][0]
            if row['status'] != 'primary_auditory_partition_accepted':
                self.assertIsNone(row['source_boundary_samples'])
        self.assertEqual(len(entries), 128)

    def test_invalid_coordinates_fail(self):
        base = self.export()
        for value in [[-1,2], [2,2], [3,2], [0,99999999], [48000,66240.0], [True,66240], [0], [0,None]]:
            changed = copy.deepcopy(base)
            changed['updates'][0]['selected_samples'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check(changed)

    def test_stale_package_fails(self):
        feedback = self.export();feedback['package_sha256']='wrong'
        with self.assertRaises(ValueError): self.check(feedback)

    def test_cannot_overwrite_accepted_or_duplicate(self):
        feedback = self.export();feedback['updates'][0]['item_id']='20'
        with self.assertRaises(ValueError): self.check(feedback)
        feedback = self.export();feedback['updates'] *= 2
        with self.assertRaises(ValueError): self.check(feedback)

    def test_target_and_status_cannot_be_forged(self):
        for key, value in [('target_text','额'), ('target_scope','target_sound'), ('boundary_samples',None), ('status','incomplete')]:
            feedback=self.export('15');feedback['updates'][0][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError): self.check(feedback)

    def test_no_training_or_crosscheck_claims(self):
        for key,value in [('training_gate',True), ('crosscheck_verified',True), ('boundary_error_ms',40), ('confirmation_method',''), ('reviewer',''), ('recorded_at','2026-10-21')]:
            feedback=self.export();feedback[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError): self.check(feedback)

    def test_full_import_only_uses_temporary_synthetic_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'synthetic-feedback.json';path.write_text(json.dumps(self.export()))
            result=validate_feedback(path,REVIEW/'package.json',ROOT)
        self.assertEqual(result['previously_accepted_item_ids'], ['20'])
        self.assertEqual(len(result['untouched_item_ids']),8)
        self.assertFalse(result['training_gate'])
        self.assertFalse(result['original_review_modified'])


if __name__ == '__main__':
    unittest.main()
