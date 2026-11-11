import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import assisted_boundary_review as assisted
from joint_review_server import load_packages, validate_feedback
from test_joint_review_server import fixture, payload
from import_joint_feedback import import_feedback, label_cells, load_training_intervals, normalize_snapshot
from review_schema import IMMUTABLE_FIELDS, REVIEW_FIELDS, immutable_digest


class JointImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)
        self.packages, _ = load_packages(self.root)
        self.body = payload(self.packages)
        self.body['packages'][0]['updates'][0]['sound_identity'] = 'e'

    def saved(self, when='2026-10-25T00:00:00Z', reviewer='TEST ONLY', body=None):
        body = copy.deepcopy(body or self.body)
        body['reviewer'] = reviewer
        result = validate_feedback(body, self.packages)
        result['recorded_at'] = when
        return result

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return path

    def assisted_saved(self, *, when='2026-10-25T01:00:00Z', verdict='accept', sound='e', overlap='no', bounds=(1280, 3520), language_mix=None):
        package = self.packages[0]
        original = package['items'][0]
        proposal = self.write('proposal.json', {'candidate_id': original['candidate_id'],
            'proposed_samples': [1600, 3200], 'human_boundary_confirmed': False})
        item = {key: original[key] for key in ['candidate_id','audio_url','audio_sha256','frames','sample_rate','source_start_sample','text']}
        item.update(package_id=package['id'], package_sha256=package['package_sha256'],
                    proposal_path=str(proposal), proposal_sha256=assisted.digest(proposal),
                    proposed_samples=[1600,3200], human_usage=None, human_overlap=None, human_reviewers=[],
                    target_scope='target_sound', target_text_hint='测', target_offset=0)
        if language_mix is not None:item['requires_mixed_confirmation']=True
        path = self.root/'joint-assisted-boundaries-v1/package.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({'schema':assisted.PACKAGE_SCHEMA,'model':'TEST ONLY','items':[item],
                                   'input_sha256':{str(proposal):assisted.digest(proposal)},'training_gate':False}))
        loaded = assisted.load_package(path, self.packages)
        result = assisted.validate_feedback({'schema':assisted.SCHEMA,'package_sha256':loaded['package_sha256'],
            'reviewer':'TEST ONLY','confirmed':True,'updates':[{'package_id':package['id'],
            'candidate_id':original['candidate_id'],'verdict':verdict,'sound_identity':sound,'listened':True,
            'selected_samples':list(bounds),'usage':'filler','overlap':overlap,'notes':'',
            **({'language_mix':language_mix} if language_mix is not None else {})}]},loaded)
        result['recorded_at'] = when
        return result

    def test_empty_realistic_import_preserves_unknown(self):
        report = import_feedback(self.root, [])
        self.assertEqual(report['counts']['answered_items'], 0)
        self.assertEqual(report['counts']['candidate_intervals'], 0)
        self.assertTrue(all(row['action'] is None for row in report['records']))
        self.assertFalse(report['training_gate'])

    def test_saved_bindings_source_coordinates_and_no_auto_gate(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        path = self.write('feedback.json', self.saved())
        report = import_feedback(self.root, [path])
        self.assertEqual(report['intervals'][0]['selected_samples'], [1600, 3200])
        self.assertEqual(report['intervals'][0]['source_samples'], [1281600, 1283200])
        self.assertEqual(report['intervals'][0]['role'], 'unassigned')
        self.assertEqual(report['intervals'][0]['action'], 1)
        self.assertFalse(report['training_gate'])
        for source, value in before.items():
            self.assertEqual(source.read_bytes(), value)

    def test_missing_sound_or_boundary_is_not_a_negative(self):
        for field, value, reason in [('sound_identity', '', 'needs_target_identity'), ('overlap', 'uncertain', 'uncertain')]:
            body = copy.deepcopy(self.body)
            body['packages'][0]['updates'][0][field] = value
            report = import_feedback(self.root, [self.write(field + '.json', self.saved(body=body))])
            self.assertEqual(report['counts']['candidate_intervals'], 0)
            self.assertEqual(report['records'][0]['reason'], reason)
        body = copy.deepcopy(self.body)
        body['packages'][0]['updates'][0].update(start_sample=None, end_sample=None, scope='')
        report = import_feedback(self.root, [self.write('partial.json', self.saved(body=body))])
        self.assertEqual(report['records'][0]['reason'], 'needs_boundary')

    def test_repeated_saves_count_one_interval(self):
        files = [self.write(str(index) + '.json', self.saved(when=f'2026-10-25T00:00:0{index}Z')) for index in range(2)]
        report = import_feedback(self.root, files + files)
        self.assertEqual(report['counts']['snapshots'], 2)
        self.assertEqual(report['counts']['candidate_intervals'], 1)
        self.assertEqual(report['counts']['distinct_source_intervals'], 1)

    def test_latest_same_reviewer_revision_preserves_history(self):
        earlier = self.write('a.json', self.saved())
        body = copy.deepcopy(self.body)
        body['packages'][0]['updates'][0].update(usage='semantic', scope='semantic_word')
        newer = self.write('b.json', self.saved(when='2026-10-25T01:00:00Z', body=body))
        report = import_feedback(self.root, [newer, earlier])
        self.assertEqual(report['intervals'][0]['action'], 0)
        self.assertEqual(len(report['records'][0]['history']), 2)

    def test_reviewer_disagreement_blocks_label(self):
        first = self.write('a.json', self.saved())
        body = copy.deepcopy(self.body)
        body['packages'][0]['updates'][0].update(usage='backchannel')
        second = self.write('b.json', self.saved(reviewer='SECOND TEST', body=body))
        report = import_feedback(self.root, [first, second])
        self.assertEqual(report['records'][0]['reason'], 'reviewer_conflict')
        self.assertEqual(report['intervals'], [])

    def test_agreement_does_not_claim_independent_crosscheck(self):
        first = self.write('a.json', self.saved())
        second = self.write('b.json', self.saved(reviewer='SECOND TEST'))
        report = import_feedback(self.root, [first, second])
        self.assertEqual(len(report['intervals']), 1)
        self.assertFalse(report['crosscheck_verified'])

    def test_different_candidates_with_conflicting_source_intervals_are_held(self):
        directory = self.root / self.packages[0]['id']
        with (directory / 'review.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        rows.append({**rows[0], 'candidate_id': 'fixture.2'})
        with (directory / 'review.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=IMMUTABLE_FIELDS + REVIEW_FIELDS)
            writer.writeheader(); writer.writerows(rows)
        source = json.loads((directory / 'source.json').read_text())
        source.update(review_rows=2, immutable_rows_sha256=immutable_digest(rows))
        (directory / 'source.json').write_text(json.dumps(source))
        self.packages, _ = load_packages(self.root)
        body = payload(self.packages)
        positive = body['packages'][0]['updates'][0]
        positive['sound_identity'] = 'e'
        negative = {**positive, 'candidate_id': 'fixture.2', 'usage': 'semantic',
                    'scope': 'semantic_word', 'start_sample': 2400, 'end_sample': 4000}
        body['packages'][0]['updates'].append(negative)
        report = import_feedback(self.root, [self.write('conflict.json', self.saved(body=body))])
        self.assertEqual(report['intervals'], [])
        self.assertEqual(len(report['source_interval_conflicts']), 1)
        self.assertEqual(report['counts']['reasons']['source_interval_conflict'], 2)

    def test_unordered_backup_does_not_override_different_answer(self):
        first = self.write('saved.json', self.saved())
        raw = copy.deepcopy(self.body)
        raw['packages'][0]['updates'][0].update(usage='semantic', scope='semantic_word')
        backup = self.write('backup.json', raw)
        report = import_feedback(self.root, [first, backup])
        self.assertEqual(report['records'][0]['reason'], 'unordered_revisions')
        normalized = normalize_snapshot(raw, self.packages)
        self.assertIsNone(normalized['recorded_at'])

    def test_tampered_coordinates_or_approval_rejected(self):
        for kind in ['coordinates', 'version', 'approval', 'timestamp']:
            bad = self.saved()
            if kind == 'coordinates': bad['packages'][0]['updates'][0]['source_samples'][0] += 1
            if kind == 'version': bad['packages'][0]['package_sha256'] = 'wrong'
            if kind == 'approval': bad['training_gate'] = True
            if kind == 'timestamp': bad['recorded_at'] = '2026-10-25T00:00:00'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                normalize_snapshot(bad, self.packages)

    def test_overlap_requires_preservation(self):
        body = copy.deepcopy(self.body)
        body['packages'][0]['updates'][0]['overlap'] = 'yes'
        report = import_feedback(self.root, [self.write('overlap.json', self.saved(body=body))])
        self.assertEqual(report['intervals'][0]['action'], 0)
        self.assertEqual(report['records'][0]['reason'], 'overlap_protection')

    def test_optional_en_is_preserved_in_default_policy(self):
        body = copy.deepcopy(self.body)
        body['packages'][0]['updates'][0]['sound_identity'] = 'en'
        path = self.write('en.json', self.saved(body=body))
        report = import_feedback(self.root, [path])
        self.assertEqual(report['intervals'][0]['action'], 0)
        self.assertEqual(report['records'][0]['reason'], 'optional_target_disabled')
        enabled = import_feedback(self.root, [path], enabled_sounds={'e', 'en'})
        self.assertEqual(enabled['intervals'][0]['action'], 1)

    def test_english_er_and_erm_are_explicit_default_targets(self):
        for sound in ['er', 'erm']:
            body = copy.deepcopy(self.body)
            body['packages'][0]['updates'][0]['sound_identity'] = sound
            path = self.write(sound + '.json', self.saved(body=body))
            report = import_feedback(self.root, [path])
            self.assertEqual(report['intervals'][0]['action'], 1)

    def test_cells_require_full_known_consistent_coverage(self):
        cells = [(0, 20), (20, 40), (40, 60), (60, 80)]
        intervals = [(0, 30, 1), (30, 40, 0), (60, 70, 0), (70, 80, 0)]
        self.assertEqual(label_cells(cells, intervals), [1, -100, -100, 0])
        self.assertEqual(label_cells([(0, 20)], [(0, 20, 1), (19, 21, 0)]), [-100])
        with self.assertRaises(ValueError): label_cells([(True, 20)], intervals)

    def test_training_reader_refuses_unqualified_import(self):
        report = import_feedback(self.root, [self.write('feedback.json', self.saved())])
        path = self.write('preview.json', report)
        with self.assertRaises(ValueError): load_training_intervals(path)

    def test_confirmed_normal_content_is_protected_with_unknown_overlap(self):
        for usage,scope in [('semantic','semantic_word'),('backchannel','target_sound'),('non_target','non_target_region')]:
            body=copy.deepcopy(self.body)
            body['packages'][0]['updates'][0].update(usage=usage,scope=scope,overlap='uncertain',sound_identity='')
            report=import_feedback(self.root,[self.write('normal.json',self.saved(body=body))])
            self.assertEqual(report['intervals'][0]['action'],0)
            self.assertEqual(report['records'][0]['selected']['overlap'],'uncertain')
            self.assertEqual(report['records'][0]['selected']['sound_identity'],'')
            self.assertFalse(report['training_gate'])

    def test_unknown_normal_scope_or_missing_range_still_does_not_make_a_label(self):
        for changes in [{'scope':'uncertain'},{'start_sample':None,'end_sample':None}]:
            body=copy.deepcopy(self.body)
            body['packages'][0]['updates'][0].update({'usage':'non_target','scope':'non_target_region','overlap':'uncertain',**changes})
            report=import_feedback(self.root,[self.write('normal.json',self.saved(body=body))])
            self.assertEqual(report['intervals'],[])

    def test_assisted_review_uses_human_range_and_preserves_machine_provenance(self):
        raw = self.assisted_saved()
        report = import_feedback(self.root,[self.write('assisted.json',raw)])
        self.assertEqual(report['intervals'][0]['selected_samples'],[1280,3520])
        self.assertEqual(report['intervals'][0]['source_samples'],[1281280,1283520])
        evidence = report['records'][0]['selected']['assisted_evidence']
        self.assertEqual(evidence,raw['updates'][0])
        self.assertEqual(evidence['machine_proposed_samples'],[1600,3200])
        self.assertEqual(report['snapshots'][0]['source_schema'],assisted.SCHEMA)
        self.assertEqual(report['snapshots'][0]['confirmation_method'],raw['confirmation_method'])
        self.assertFalse(report['training_gate'])

    def test_original_and_assisted_snapshots_consolidate_one_item_by_original_time(self):
        first = self.write('original.json',self.saved())
        second = self.write('assisted.json',self.assisted_saved())
        report = import_feedback(self.root,[first,second,second])
        self.assertEqual(report['counts']['answered_items'],1)
        self.assertEqual(report['counts']['candidate_intervals'],1)
        self.assertEqual(len(report['records'][0]['history']),2)
        self.assertEqual(report['intervals'][0]['selected_samples'],[1280,3520])

    def test_assisted_range_doubt_never_becomes_a_negative_or_accepted_interval(self):
        for verdict in ['adjust','uncertain']:
            raw = self.assisted_saved(verdict=verdict)
            report = import_feedback(self.root,[self.write('assisted.json',raw)])
            self.assertEqual(report['intervals'],[])
            self.assertIsNone(report['records'][0]['action'])
            self.assertIsNone(report['records'][0]['selected']['selected_samples'])
            self.assertEqual(report['records'][0]['selected']['assisted_evidence']['selected_samples'],[1280,3520])

    def test_assisted_unknown_fields_remain_excluded(self):
        for kwargs,reason in [({'sound':''},'needs_target_identity'),({'overlap':'uncertain'},'uncertain')]:
            raw = self.assisted_saved(**kwargs)
            report = import_feedback(self.root,[self.write('assisted.json',raw)])
            self.assertEqual(report['intervals'],[])
            self.assertEqual(report['records'][0]['reason'],reason)

    def test_assisted_mixed_status_is_preserved_without_inference_from_text(self):
        for value in ['yes','no','uncertain']:
            report=import_feedback(self.root,[self.write('assisted.json',self.assisted_saved(language_mix=value))])
            self.assertEqual(report['records'][0]['selected']['assisted_evidence']['reviewed_language_mix'],value)
            self.assertFalse(report['training_gate'])

    def test_assisted_forged_coordinates_gate_or_unknown_package_are_rejected(self):
        original = self.assisted_saved()
        for kind in ['coordinates','gate','version']:
            raw = copy.deepcopy(original)
            if kind=='coordinates':raw['updates'][0]['source_boundary_samples'][0]+=1
            if kind=='gate':raw['training_gate']=True
            if kind=='version':raw['package_sha256']='unknown'
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                import_feedback(self.root,[self.write('assisted.json',raw)])

    def test_assisted_import_remains_unqualified_for_training(self):
        report = import_feedback(self.root,[self.write('assisted.json',self.assisted_saved())])
        with self.assertRaises(ValueError):load_training_intervals(self.write('preview.json',report))

    def test_cli_uses_both_feedback_directories_under_explicit_root(self):
        directory = self.root/'joint-assisted-feedback'
        directory.mkdir()
        (directory/'review.json').write_text(json.dumps(self.assisted_saved()))
        target = self.root/'preview.json'
        run = subprocess.run([sys.executable,str(Path(__file__).with_name('import_joint_feedback.py')),
                              '--root',str(self.root),'--output',str(target)],capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stderr)
        report = json.loads(target.read_text())
        self.assertEqual(report['counts']['answered_items'],1)
        self.assertEqual(report['counts']['snapshots'],1)


if __name__ == '__main__':
    unittest.main()
