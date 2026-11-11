import copy
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest

import assisted_boundary_review as review
from joint_review_server import load_packages, make_server
from test_joint_review_server import fixture


class AssistedBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)
        self.packages, _ = load_packages(self.root)
        p, item = self.packages[0], self.packages[0]['items'][0]
        proposal = self.root / 'proposal.json'
        proposal.write_text(json.dumps({'candidate_id': item['candidate_id'], 'proposed_samples': [1600, 3200], 'human_boundary_confirmed': False}))
        entry = {k: item[k] for k in ['candidate_id', 'audio_sha256', 'audio_url', 'sample_rate', 'frames', 'source_start_sample', 'text']}
        entry.update(package_id=p['id'], package_sha256=p['package_sha256'], proposed_samples=[1600, 3200],
                     proposal_path=str(proposal), proposal_sha256=review.digest(proposal), target_text_hint='测', target_offset=0,
                     human_usage='filler', human_overlap='no', human_reviewers=['ORIGINAL TEST ONLY'])
        package = {'schema': review.PACKAGE_SCHEMA, 'model': 'TEST ONLY', 'items': [entry],
                   'input_sha256': {str(proposal): review.digest(proposal)}, 'training_gate': False}
        self.path = self.root / 'joint-assisted-boundaries-v1/package.json'
        self.path.parent.mkdir()
        self.path.write_text(json.dumps(package))
        self.loaded = review.load_package(self.path, self.packages)
        self.payload = {'schema': review.SCHEMA, 'package_sha256': self.loaded['package_sha256'],
                        'reviewer': 'BOUNDARY TEST ONLY', 'confirmed': True,
                        'updates': [{'package_id': p['id'], 'candidate_id': item['candidate_id'],
                                     'verdict': 'accept', 'sound_identity': 'e', 'listened': True, 'notes': ''}]}

    def test_accepted_assisted_bounds_preserve_machine_and_human_provenance(self):
        result = review.validate_feedback(self.payload, self.loaded)
        entry = result['updates'][0]
        self.assertEqual(entry['boundary_samples'], [1600, 3200])
        self.assertEqual(entry['source_boundary_samples'], [1281600, 1283200])
        self.assertEqual(entry['usage_reviewers'], ['ORIGINAL TEST ONLY'])
        self.assertEqual(entry['annotation_method'], 'machine_proposal_with_human_range_check')
        self.assertFalse(result['training_gate'])
        self.assertFalse(result['crosscheck_verified'])
        self.assertIsNone(entry['boundary_error_ms'])

    def test_adjust_or_uncertain_does_not_accept_machine_range(self):
        for verdict in ['adjust', 'uncertain']:
            payload = copy.deepcopy(self.payload)
            payload['updates'][0]['verdict'] = verdict
            entry = review.validate_feedback(payload, self.loaded)['updates'][0]
            self.assertIsNone(entry['boundary_samples'])
            self.assertEqual(entry['boundary_status'], 'needs_review')

    def test_unknown_sound_is_not_filled_from_text(self):
        for value in ['', 'uncertain']:
            payload = copy.deepcopy(self.payload)
            payload['updates'][0]['sound_identity'] = value
            entry = review.validate_feedback(payload, self.loaded)['updates'][0]
            self.assertFalse(entry['sound_identity_confirmed'])

    def test_saved_feedback_rebuilds_exact_ranges_and_original_timestamp(self):
        saved = review.validate_feedback(self.payload, self.loaded)
        self.assertEqual(review.validate_saved_feedback(saved, self.loaded), saved)

    def test_saved_forged_acceptance_or_qualification_is_rejected(self):
        saved = review.validate_feedback(self.payload, self.loaded)
        for kind in ['range', 'gate', 'timestamp', 'proposal']:
            bad = copy.deepcopy(saved)
            if kind == 'range': bad['updates'][0]['source_boundary_samples'][0] += 1
            if kind == 'gate': bad['training_gate'] = True
            if kind == 'timestamp': bad['recorded_at'] = '2026-10-25T00:00:00'
            if kind == 'proposal': bad['updates'][0]['proposal_sha256'] = 'changed'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                review.validate_saved_feedback(bad, self.loaded)

    def test_new_usage_suggestion_does_not_become_human_confirmation(self):
        loaded = copy.deepcopy(self.loaded)
        item = loaded['package']['items'][0]
        item.update(human_usage=None, human_overlap=None, human_reviewers=[], suggested_usage='filler')
        with self.assertRaises(ValueError): review.validate_feedback(self.payload, loaded)
        payload = copy.deepcopy(self.payload)
        payload['updates'][0].update(usage='semantic', overlap='uncertain')
        result = review.validate_feedback(payload, loaded)
        self.assertIsNone(result['updates'][0]['original_human_usage'])
        self.assertEqual(result['updates'][0]['reviewed_usage'], 'semantic')
        self.assertEqual(result['updates'][0]['reviewed_overlap'], 'uncertain')
        self.assertEqual(review.validate_saved_feedback(result, loaded), result)

    def test_unheard_stale_duplicate_and_unknown_items_are_rejected(self):
        for kind in ['unheard', 'version', 'duplicate', 'unknown']:
            payload = copy.deepcopy(self.payload)
            if kind == 'unheard': payload['updates'][0]['listened'] = False
            if kind == 'version': payload['package_sha256'] = 'stale'
            if kind == 'duplicate': payload['updates'] *= 2
            if kind == 'unknown': payload['updates'][0]['candidate_id'] = 'missing'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                review.validate_feedback(payload, self.loaded)

    def test_source_change_is_detected_before_acceptance(self):
        Path(self.loaded['package']['items'][0]['proposal_path']).write_text('{}')
        with self.assertRaises(ValueError): review.validate_feedback(self.payload, self.loaded)
        with self.assertRaises(ValueError): review.load_package(self.path, self.packages)

    def test_proposed_range_cannot_change_source_audio_binding(self):
        package = copy.deepcopy(self.loaded['package'])
        package['items'][0]['audio_sha256'] = 'changed'
        self.path.write_text(json.dumps(package))
        with self.assertRaises(ValueError): review.load_package(self.path, self.packages)

    def test_public_data_omits_local_paths_and_source_manifest(self):
        data = review.public_package(self.loaded)
        self.assertNotIn('input_sha256', data)
        self.assertNotIn('proposal_path', data['items'][0])
        self.assertEqual(data['items'][0]['proposed_samples'], [1600, 3200])

    def test_microadjust_keeps_machine_range_and_updates_source_coordinates(self):
        self.payload['updates'][0]['selected_samples'] = [1280, 3520]
        result = review.validate_feedback(self.payload, self.loaded)
        row = result['updates'][0]
        self.assertEqual(row['machine_proposed_samples'], [1600, 3200])
        self.assertEqual(row['boundary_samples'], [1280, 3520])
        self.assertEqual(row['source_boundary_samples'], [1281280, 1283520])
        self.assertEqual(row['annotation_method'], 'machine_proposal_with_human_range_adjustment')
        self.assertEqual(review.validate_saved_feedback(result, self.loaded), result)

    def test_invalid_microadjust_is_rejected_even_when_not_accepting(self):
        for bounds in [[True, 3200], [0, 16001], [3200, 1600], [1600.5, 3200], [1600]]:
            self.payload['updates'][0].update(selected_samples=bounds, verdict='adjust')
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                review.validate_feedback(self.payload, self.loaded)

    def test_unresolved_machine_range_is_retained_and_never_accepted_implicitly(self):
        package = copy.deepcopy(self.loaded['package'])
        item = package['items'][0]
        item.update(proposed_samples=None, range_status='unresolved', preview_samples=[0, 16000])
        path = Path(item['proposal_path'])
        path.write_text(json.dumps({'candidate_id': item['candidate_id'], 'proposed_samples': None,
                                    'human_boundary_confirmed': False}))
        item['proposal_sha256'] = package['input_sha256'][str(path)] = review.digest(path)
        self.path.write_text(json.dumps(package))
        loaded = review.load_package(self.path, self.packages)
        self.payload['package_sha256'] = loaded['package_sha256']
        with self.assertRaises(ValueError): review.validate_feedback(self.payload, loaded)
        self.payload['updates'][0]['verdict'] = 'uncertain'
        row = review.validate_feedback(self.payload, loaded)['updates'][0]
        self.assertIsNone(row['boundary_samples'])
        self.assertIsNone(row['machine_proposed_samples'])
        self.payload['updates'][0].update(verdict='accept', selected_samples=[1600, 3200])
        result = review.validate_feedback(self.payload, loaded)
        self.assertEqual(result['updates'][0]['annotation_method'], 'human_range_with_machine_unresolved')
        self.assertEqual(review.validate_saved_feedback(result, loaded), result)

    def test_new_review_can_correct_prior_usage_without_erasing_it(self):
        self.loaded['package']['items'][0]['allow_usage_revision'] = True
        self.payload['updates'][0].update(usage='backchannel', overlap='yes')
        row = review.validate_feedback(self.payload, self.loaded)['updates'][0]
        self.assertEqual(row['original_human_usage'], 'filler')
        self.assertEqual(row['original_human_overlap'], 'no')
        self.assertEqual(row['reviewed_usage'], 'backchannel')
        self.assertEqual(row['reviewed_overlap'], 'yes')

    def test_tail_extension_and_original_machine_bounds_are_saved_separately(self):
        item = self.loaded['package']['items'][0]
        item.update(original_proposed_samples=[1600, 2560],
                    tail_extension={'method':'energy_tail_suggestion_v1','delta_ms':40,'status':'quiet_patch_found'})
        result = review.validate_feedback(self.payload, self.loaded)
        row = result['updates'][0]
        self.assertEqual(row['original_machine_proposed_samples'], [1600, 2560])
        self.assertEqual(row['machine_proposed_samples'], [1600, 3200])
        self.assertEqual(row['tail_extension']['delta_ms'], 40)
        self.assertEqual(review.validate_saved_feedback(result, self.loaded), result)
        bad = copy.deepcopy(result)
        bad['updates'][0]['tail_extension']['delta_ms'] = 80
        with self.assertRaises(ValueError): review.validate_saved_feedback(bad, self.loaded)

    def test_mixed_language_evidence_requires_explicit_field_and_preserves_unknown(self):
        self.loaded['package']['items'][0]['requires_mixed_confirmation']=True
        with self.assertRaises(ValueError):review.validate_feedback(self.payload,self.loaded)
        for value in ['yes','no','uncertain']:
            self.payload['updates'][0]['language_mix']=value
            result=review.validate_feedback(self.payload,self.loaded)
            self.assertEqual(result['updates'][0]['reviewed_language_mix'],value)
            self.assertEqual(review.validate_saved_feedback(result,self.loaded),result)
            self.assertFalse(result['training_gate'])

    def test_new_batch_restores_feedback_later_submitted_to_previous_batch(self):
        second = self.root / 'joint-assisted-boundaries-v2/package.json'
        second.parent.mkdir()
        package = copy.deepcopy(self.loaded['package'])
        package['previous_package_sha256'] = self.loaded['package_sha256']
        second.write_text(json.dumps(package))
        third = self.root / 'joint-assisted-boundaries-v3/package.json'
        third.parent.mkdir()
        package['previous_package_sha256'] = review.digest(second)
        third.write_text(json.dumps(package))
        server = make_server(self.root, self.root / 'joint-feedback', 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host = f'127.0.0.1:{server.server_port}'
        client = HTTPConnection(host)
        self.addCleanup(client.close)
        headers = {'Content-Type':'application/json','Origin':'http://'+host,'X-Hearlo-Review':'1'}
        client.request('POST','/api/assisted-feedback',json.dumps(self.payload),headers)
        response = client.getresponse()
        self.assertEqual(response.status,201);response.read()
        client.request('GET','/api/assisted-package')
        response = client.getresponse()
        data = json.loads(response.read())
        self.assertEqual(data['previous_package_sha256'],review.digest(second))
        self.assertEqual(next(iter(data['saved_answers'].values()))['boundary_samples'],[1600,3200])
        current = copy.deepcopy(self.payload)
        current['package_sha256'] = review.digest(second)
        current['updates'][0]['selected_samples'] = [1280,3520]
        client.request('POST','/api/assisted-feedback',json.dumps(current),headers)
        response = client.getresponse()
        self.assertEqual(response.status,201);response.read()
        client.request('GET','/api/assisted-package')
        response = client.getresponse()
        self.assertEqual(next(iter(json.loads(response.read())['saved_answers'].values()))['boundary_samples'],[1280,3520])

    def test_saved_progress_restores_latest_opinion_and_retains_both_snapshots(self):
        directory = self.root / 'joint-assisted-feedback'
        directory.mkdir()
        first = review.validate_feedback(self.payload, self.loaded)
        first['recorded_at'] = '2026-10-25T12:00:00+00:00'
        second = copy.deepcopy(first)
        second['recorded_at'] = '2026-10-25T13:00:00+00:00'
        second['updates'][0]['notes'] = 'Later opinion'
        (directory / 'z-first.json').write_text(json.dumps(first))
        (directory / 'a-second.json').write_text(json.dumps(second))
        state = review.saved_progress(self.loaded, directory)
        row = next(iter(state.values()))
        self.assertEqual(row['notes'], 'Later opinion')
        self.assertEqual(row['reviewer'], self.payload['reviewer'])
        self.assertEqual(len(list(directory.glob('*.json'))), 2)

    def test_saved_progress_rejects_forged_coordinates(self):
        directory = self.root / 'joint-assisted-feedback'
        directory.mkdir()
        saved = review.validate_feedback(self.payload, self.loaded)
        saved['updates'][0]['boundary_samples'] = [1, 2]
        (directory / 'forged.json').write_text(json.dumps(saved))
        with self.assertRaises(ValueError): review.saved_progress(self.loaded, directory)

    def test_http_assisted_save_separate_from_original_feedback(self):
        server = make_server(self.root, self.root / 'joint-feedback', 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host = f'127.0.0.1:{server.server_port}'
        client = HTTPConnection(host)
        self.addCleanup(client.close)
        client.request('GET', '/api/assisted-package')
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())['package_sha256'], self.loaded['package_sha256'])
        headers = {'Content-Type': 'application/json', 'Origin': 'http://' + host, 'X-Hearlo-Review': '1'}
        client.request('POST', '/api/assisted-feedback', json.dumps(self.payload), headers)
        response = client.getresponse()
        self.assertEqual(response.status, 201)
        response.read()
        self.assertEqual(len(list((self.root / 'joint-assisted-feedback').glob('*.json'))), 1)
        self.assertFalse((self.root / 'joint-feedback').exists())
        client.request('GET', '/api/assisted-package')
        response = client.getresponse()
        saved = json.loads(response.read())['saved_answers']
        self.assertEqual(len(saved), 1)
        self.assertEqual(next(iter(saved.values()))['boundary_samples'], [1600, 3200])
        headers['Origin'] = 'http://untrusted.test'
        client.request('POST', '/api/assisted-feedback', json.dumps(self.payload), headers)
        response = client.getresponse()
        self.assertEqual(response.status, 403)
        response.read()

    def test_http_old_and_new_batches_keep_distinct_versions(self):
        second = self.root / 'joint-assisted-boundaries-v2/package.json'
        second.parent.mkdir()
        package = copy.deepcopy(self.loaded['package'])
        package['batch_note'] = 'SECOND TEST VERSION'
        second.write_text(json.dumps(package))
        server = make_server(self.root, self.root / 'joint-feedback', 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = HTTPConnection(f'127.0.0.1:{server.server_port}')
        self.addCleanup(client.close)
        for url, expected in [('/api/assisted-package', review.digest(second)),
                              ('/api/assisted-package?batch=joint-assisted-boundaries-v1', self.loaded['package_sha256'])]:
            client.request('GET', url)
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())['package_sha256'], expected)


if __name__ == '__main__':
    unittest.main()
