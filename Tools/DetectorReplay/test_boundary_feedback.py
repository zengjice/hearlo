import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
import wave

import test_quality_review as pilot_tests
from import_boundary_feedback import validate_feedback
from quality_review import digest, source_fields, REVIEW_FIELDS

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / 'build/review/chinese-boundary-proposals-v1/feedback.js'


class BoundaryFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.fixture = pilot_tests.PackageTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.package, self.item = self.fixture.root, self.fixture.package, self.fixture.item
        self.item.update(language='zh', character='呃', hint_text='呃')
        path = self.package / 'plan.json'
        plan = json.loads(path.read_text())
        plan['selected'][0].update(language='zh', character='呃', hint_text='呃')
        path.write_text(json.dumps(plan))
        (self.package / 'manifest.json').write_text(json.dumps(self.fixture.manifest))
        self.row = dict(source_fields(self.item), **dict.fromkeys(REVIEW_FIELDS, ''))
        self.row.update(review_usage='filler', review_overlap='no', reviewer='usage-test', crosscheck_needed='no')
        self.fixture.write_rows([self.row])
        self.proposals = self.root / 'proposals'
        directory = self.proposals / '01'
        directory.mkdir(parents=True)
        self.proposal = dict(id='01', valid_proposal=True, reviewed=False,
                             proposed_interval_in_review_samples=[500, 1000], previews=[])
        with wave.open(str(self.fixture.clip)) as source:
            for name, first, last in [('1-before.wav', 200, 500), ('2-candidate.wav', 500, 1000),
                                      ('3-after.wav', 1000, 1300)]:
                source.setpos(first)
                path = directory / name
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams(source.getparams())
                    wav.writeframes(source.readframes(last - first))
                self.proposal['previews'].append(dict(file=name, source_samples=[first, last], sha256=digest(path)))
        self.proposal_path = directory / 'proposal.json'
        self.proposal_path.write_text(json.dumps(self.proposal))
        self.feedback = self.export(dict(complete='yes', extra_words='no', residual='no'))
        self.path = self.root / 'synthetic-feedback.json'

    def export(self, answers):
        paths = [self.fixture.clip] + [self.proposal_path.parent / p['file'] for p in self.proposal['previews']]
        item = dict(item_id='01', usage=self.row['review_usage'], start_seconds=.5, end_seconds=1,
                    candidate_samples=[500, 1000], proposal_sha256=digest(self.proposal_path),
                    audio_sha256={str(p.relative_to(self.root)): digest(p) for p in paths})
        data = dict(base_review_sha256=digest(self.package / 'review.csv'),
                    base_manifest_sha256=digest(self.package / 'manifest.json'), items=[item])
        command = ['node', '-e', '''const fs=require('fs'),vm=require('vm');
const input=JSON.parse(fs.readFileSync(0,'utf8')),context=vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),context);
process.stdout.write(JSON.stringify(context.buildBoundaryFeedback(input.data,{'01':input.answers},'boundary-test',true)));''', str(BUILDER)]
        return json.loads(subprocess.check_output(command, input=json.dumps(dict(data=data, answers=answers)), text=True))

    def check(self, feedback=None):
        self.path.write_text(json.dumps(self.feedback if feedback is None else feedback))
        return validate_feedback(self.path, self.package, self.proposals, self.root)

    def test_actual_js_export_preserves_usage_and_maps_boundary_provenance(self):
        before = {p: digest(p) for p in self.root.rglob('*') if p.is_file()}
        result = self.check()
        row = result['updates'][0]
        self.assertEqual(row['status'], 'primary_auditory_partition_accepted')
        self.assertEqual((row['start_source_seconds'], row['end_source_seconds']), (1.5, 2.0))
        self.assertEqual((row['usage_reviewer'], row['boundary_reviewer']), ('usage-test', 'boundary-test'))
        self.assertFalse(result['training_gate'])
        self.assertFalse(result['crosscheck_verified'])
        self.assertIsNone(result['boundary_error_ms'])
        self.assertEqual(before, {p: digest(p) for p in before})

    def test_partial_uncertain_and_conflicted_answers_never_get_boundaries(self):
        for answers, expected in [({'complete': 'yes'}, 'incomplete'),
                                  ({'complete': 'uncertain'}, 'needs_review'),
                                  ({'complete': 'yes', 'extra_words': 'no', 'residual': 'no',
                                    'original_conflict': True}, 'needs_review'),
                                  ({'notes': 'Need another listen'}, 'incomplete')]:
            with self.subTest(answers=answers):
                row = self.check(self.export(answers))['updates'][0]
                self.assertEqual(row['status'], expected)
                self.assertIsNone(row['start_source_seconds'])
                self.assertIsNone(row['end_source_seconds'])

    def test_semantic_usage_is_preserved(self):
        self.row['review_usage'] = 'semantic'
        self.fixture.write_rows([self.row])
        result = self.check(self.export(dict(complete='yes', extra_words='no', residual='no')))
        self.assertEqual(result['updates'][0]['usage'], 'semantic')

    def test_stale_csv_manifest_or_proposal_rejected(self):
        for key in ['base_review_sha256', 'base_manifest_sha256']:
            feedback = copy.deepcopy(self.feedback)
            feedback[key] = '0' * 64
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Stale or mismatched'):
                self.check(feedback)
        self.proposal['candidate_note'] = 'changed after listening'
        self.proposal_path.write_text(json.dumps(self.proposal))
        with self.assertRaisesRegex(ValueError, 'proposal changed'):
            self.check()

    def test_unknown_duplicate_or_empty_updates_rejected(self):
        for updates in [[], [dict(self.feedback['updates'][0], item_id='../unknown')],
                        self.feedback['updates'] * 2]:
            feedback = dict(self.feedback, updates=updates)
            with self.subTest(updates=len(updates)), self.assertRaises(ValueError):
                self.check(feedback)

    def test_forged_decision_or_changed_coordinates_rejected(self):
        for change in [dict(answers=dict(complete=None, extra_words='no', residual='no')),
                       dict(fields=dict(review_start_clip_sec=.6, review_end_clip_sec=1)),
                       dict(candidate_samples=[500, 1001]), dict(group='semantic_boundaries'),
                       dict(boundary_uncertain=True), dict(audio_sha256={})]:
            feedback = copy.deepcopy(self.feedback)
            feedback['updates'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(feedback)

    def test_missing_attestation_and_false_quality_claims_rejected(self):
        for change in [dict(reviewer=' '), dict(confirmation_method='automatic'),
                       dict(recorded_at='2026-10-21'), dict(training_gate=True),
                       dict(crosscheck_verified=True), dict(boundary_error_ms=40)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(dict(self.feedback, **change))

    def test_changed_preview_pcm_rejected_even_after_updating_all_hashes(self):
        preview = self.proposal['previews'][1]
        path = self.proposal_path.parent / preview['file']
        content = bytearray(path.read_bytes()); content[-1] ^= 1; path.write_bytes(content)
        preview['sha256'] = digest(path)
        self.proposal_path.write_text(json.dumps(self.proposal))
        forged = self.export(dict(complete='yes', extra_words='no', residual='no'))
        with self.assertRaisesRegex(ValueError, 'PCM differs'):
            self.check(forged)

    def test_nonadjacent_context_rejected(self):
        self.proposal['previews'][0]['source_samples'] = [201, 501]
        self.proposal_path.write_text(json.dumps(self.proposal))
        with self.assertRaisesRegex(ValueError, 'not adjacent'):
            self.check(self.export(dict(complete='yes', extra_words='no', residual='no')))

    def test_existing_boundary_cannot_be_overwritten(self):
        self.row.update(review_start_clip_sec='.4', review_end_clip_sec='.9')
        self.fixture.write_rows([self.row])
        with self.assertRaisesRegex(ValueError, 'must not be replaced'):
            self.check(self.export(dict(complete='yes', extra_words='no', residual='no')))

    def test_cli_writes_new_report_without_replacing_feedback(self):
        self.path.write_text(json.dumps(self.feedback)); before = digest(self.path)
        output = self.root / 'validated.json'
        command = [sys.executable, str(Path(__file__).with_name('import_boundary_feedback.py')),
                   '--feedback', str(self.path), '--review', str(self.package),
                   '--proposals', str(self.proposals), '--output', str(output)]
        result = subprocess.run(command, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_text())['updates'][0]['status'], 'primary_auditory_partition_accepted')
        for path in (output, self.path, self.package / 'review.csv'):
            saved = digest(path)
            result = subprocess.run(command[:-1] + [str(path)], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(digest(path), saved)
        self.assertEqual(digest(self.path), before)


if __name__ == '__main__':
    unittest.main()
