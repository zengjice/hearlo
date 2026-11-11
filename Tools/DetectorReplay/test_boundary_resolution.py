import copy
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from import_boundary_resolution import validate_feedback, validate_payload
from quality_review import digest

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / 'build/review/chinese-boundary-resolution-v3'


class ResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = json.loads((REVIEW / 'package.json').read_text())
        cls.sha = digest(REVIEW / 'package.json')

    def export(self, **changes):
        entry = dict(selected_samples=[48000,65920], complete='yes', extra_words='no', residual='no',
                     conflict=False, notes='synthetic', reaffirm_unchanged_boundary=False, correction_reason='')
        entry.update(changes)
        script = "const fs=require('fs'),m=require(process.argv[1]),i=JSON.parse(fs.readFileSync(0,'utf8'));try{process.stdout.write(JSON.stringify({feedback:m.buildFeedback(i.data,i.entries,'synthetic-test',true)}));}catch(e){process.stdout.write(JSON.stringify({error:e.message}));}"
        output = subprocess.check_output(['node','-e',script,str(REVIEW/'feedback.js')],text=True,
                  input=json.dumps({'data':{'package':self.package,'package_sha256':self.sha},'entries':{'16':entry}}))
        result = json.loads(output)
        if 'error' in result:
            raise ValueError(result['error'])
        return result['feedback']

    def check(self, feedback):
        return validate_payload(feedback,self.package,self.sha)

    def test_unchanged_without_explicit_correction_stays_pending(self):
        row = self.check(self.export())['updates'][0]
        self.assertEqual(row['status'],'needs_review')
        self.assertIsNone(row['boundary_samples'])

    def test_explicit_correction_retains_history(self):
        row = self.check(self.export(reaffirm_unchanged_boundary=True,correction_reason='synthetic correction'))['updates'][0]
        self.assertEqual(row['boundary_samples'],[48000,65920])
        self.assertEqual(row['previous_feedback']['answers']['residual'],'no')
        self.assertEqual(row['previous_feedback']['previous_feedback']['answers']['residual'],'yes')
        self.assertTrue(row['requires_crosscheck'])
        self.assertFalse(row['crosscheck_verified'])

    def test_changed_interval_uses_original_validation(self):
        row = self.check(self.export(selected_samples=[48000,66240]))['updates'][0]
        self.assertEqual(row['boundary_samples'],[48000,66240])
        self.assertFalse(row['reaffirm_unchanged_boundary'])

    def test_reason_is_required_in_browser_and_importer(self):
        with self.assertRaises(ValueError):
            self.export(reaffirm_unchanged_boundary=True)
        feedback=self.export(reaffirm_unchanged_boundary=True,correction_reason='synthetic')
        feedback['updates'][0]['correction_reason']=' '
        with self.assertRaises(ValueError):self.check(feedback)

    def test_reaffirmation_never_overrides_bad_or_uncertain_answers(self):
        valid=self.export(reaffirm_unchanged_boundary=True,correction_reason='synthetic')
        for answers in itertools.product([None,'yes','no','uncertain'],repeat=3):
            if answers==('yes','no','no'):continue
            feedback=copy.deepcopy(valid)
            feedback['updates'][0]['answers']=dict(zip(['complete','extra_words','residual'],answers))
            with self.subTest(answers=answers),self.assertRaises(ValueError):self.check(feedback)
        for change in [dict(conflict=True),dict(residual='yes'),dict(selected_samples=[48000,66240])]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.export(reaffirm_unchanged_boundary=True,correction_reason='synthetic',**change)

    def test_stale_source_and_forged_status_fail(self):
        for key,value in [('previous_feedback_sha256','stale'),('package_sha256','stale'),('schema_version',2)]:
            feedback=self.export();feedback[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.check(feedback)
        feedback=self.export();feedback['updates'][0]['status']='primary_auditory_partition_accepted'
        feedback['updates'][0]['boundary_samples']=[48000,65920]
        with self.assertRaises(ValueError):self.check(feedback)

    def test_accepted_items_and_duplicate_are_rejected(self):
        feedback=self.export();feedback['updates'][0]['item_id']='20'
        with self.assertRaises(ValueError):self.check(feedback)
        feedback=self.export();feedback['updates']*=2
        with self.assertRaises(ValueError):self.check(feedback)

    def test_synthetic_full_import_never_changes_real_labels(self):
        before=digest(ROOT/'build/research/chinese-reviewed-boundaries-v2/rescore.json')
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'synthetic.json'
            file.write_text(json.dumps(self.export(reaffirm_unchanged_boundary=True,correction_reason='synthetic correction')))
            result=validate_feedback(file,REVIEW/'package.json',ROOT)
        self.assertEqual(len(result['previously_accepted_item_ids']),9)
        self.assertFalse(result['training_gate'])
        self.assertFalse(result['original_review_modified'])
        self.assertEqual(before,digest(ROOT/'build/research/chinese-reviewed-boundaries-v2/rescore.json'))


if __name__=='__main__':
    unittest.main()
