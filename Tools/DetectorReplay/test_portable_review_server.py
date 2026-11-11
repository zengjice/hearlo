"""Test-only feedback is written exclusively to TemporaryDirectory."""
from http.client import HTTPConnection
import json
import re
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from portable_review_server import ROOT, make_server


class DirectSaveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.destination = Path(self.temp.name) / 'test-only-feedback'
        self.server = make_server(ROOT, self.destination, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.host = f'127.0.0.1:{self.server.server_port}'
        package = json.loads((ROOT / 'build/review/aishell1-normal-v1/package.json').read_text())
        manifest = json.loads((ROOT / 'build/review/aishell1-normal-v1/page-manifest.json').read_text())
        self.payload = dict(
            schema='hearlo-read-speech-review-v1', package_sha256=manifest['package_sha256'],
            recorded_at='2026-11-03T00:00:00Z',
            confirmation_method='Reviewer confirms listening to the full original audio of each answered item',
            updates=[dict(item_id=r['id'], usage='uncertain', listened_full_original=True,
                          notes='SYNTHETIC HTTP TEST, NOT HUMAN FEEDBACK', audio_sha256=r['audio_sha256'])
                     for r in package['rows']],
            crosscheck_verified=False, independent_blind_evaluation=False,
            training_gate=False, quality_accepted=False,
        )

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, method, path, payload=None, headers=None):
        connection = HTTPConnection(self.host, timeout=5)
        all_headers = {'Origin': 'http://' + self.host, 'X-Hearlo-Review': '1',
                       'Content-Type': 'application/json'}
        all_headers.update(headers or {})
        connection.request(method, path, json.dumps(payload) if payload else None, all_headers)
        response = connection.getresponse()
        status, data = response.status, response.read()
        connection.close()
        return status, data

    def test_hosted_pages_no_longer_download_and_do_not_expose_files(self):
        for path in ('/normal.html', '/smooth.html', '/continuous.html', '/interval.html'):
            status, body = self.request('GET', path)
            self.assertEqual(status, 200)
            self.assertIn(b'connect-src \'self\'', body)
            self.assertIn(b'/portable_review.js', body)
            self.assertNotIn(b'createObjectURL', body)
            self.assertNotIn(b'link.download', body)
        self.assertEqual(self.request('GET', '/../../README.md')[0], 404)

    def test_normal_feedback_persisted_and_duplicate_is_idempotent(self):
        status, body = self.request('POST', '/api/feedback/normal', self.payload)
        self.assertEqual(status, 201)
        receipt = json.loads(body)
        self.assertTrue(receipt['saved'])
        self.assertEqual(receipt['count'], 6)
        self.assertEqual(json.loads((self.destination / receipt['file']).read_text()), self.payload)
        self.assertEqual(self.request('POST', '/api/feedback/normal', self.payload)[0], 201)
        self.assertEqual(len(list(self.destination.glob('*.json'))), 1)

    def test_smooth_feedback_is_saved_in_original_schema(self):
        manifest = json.loads((ROOT / 'build/review/strong-fade-ab-v1/portable-package.json').read_text())
        payload = dict(schema='hearlo-fade-listening-v1', package_sha256=manifest['package_sha256'],
                       package=manifest['package'], recorded_at='2026-11-03T00:00:00Z',
                       confirmation_method='Reviewer confirms listening to original, old strong and smooth strong',
                       smoothness='uncertain', normal_content_damage='uncertain',
                       notes='SYNTHETIC HTTP TEST, NOT HUMAN FEEDBACK')
        status, body = self.request('POST', '/api/feedback/smooth', payload)
        self.assertEqual(status, 201)
        self.assertEqual(json.loads((self.destination / json.loads(body)['file']).read_text()), payload)

    def test_rejects_unconfirmed_wrong_package_and_cross_origin(self):
        for bad in ({**self.payload, 'package_sha256': 'wrong'}, {**self.payload, 'confirmation_method': ''}):
            self.assertEqual(self.request('POST', '/api/feedback/normal', bad)[0], 400)
        self.assertEqual(self.request('POST', '/api/feedback/normal', self.payload,
                                      {'Origin': 'https://example.com'})[0], 403)
        self.assertFalse(self.destination.exists())

    def test_continuous_comparison_cannot_reuse_old_feedback(self):
        old = json.loads((ROOT / 'build/review/strong-fade-ab-v1/portable-package.json').read_text())
        current = json.loads((ROOT / 'build/review/continuous-fade-ab-v1/portable-package.json').read_text())
        payload = dict(schema='hearlo-fade-listening-v1', package_sha256=old['package_sha256'],
                       package=old['package'], recorded_at='2026-11-03T00:00:00Z',
                       confirmation_method='Reviewer confirms listening to original, old strong and smooth strong',
                       smoothness='uncertain', normal_content_damage='uncertain',
                       notes='SYNTHETIC HTTP TEST, NOT HUMAN FEEDBACK')
        self.assertEqual(self.request('POST', '/api/feedback/continuous', payload)[0], 400)
        payload.update(package_sha256=current['package_sha256'], package=current['package'])
        status, body = self.request('POST', '/api/feedback/continuous', payload)
        self.assertEqual(status, 201)
        receipt = json.loads(body)
        self.assertTrue(receipt['file'].startswith('continuous-'))
        self.assertEqual(json.loads((self.destination / receipt['file']).read_text()), payload)

    def test_write_failure_never_reports_saved(self):
        with patch('pathlib.Path.mkdir', side_effect=OSError('test failure')):
            status, body = self.request('POST', '/api/feedback/normal', self.payload)
        self.assertEqual(status, 500)
        self.assertNotIn('saved', json.loads(body))

    def interval_payload(self):
        manifest = json.loads((ROOT / 'build/review/interval-fade-v1/portable-package.json').read_text())
        return dict(schema='hearlo-interval-listening-v1', package_sha256=manifest['package_sha256'],
                    package=manifest['package'], recorded_at='2026-11-03T00:00:00Z',
                    confirmation_method='Reviewer confirms listening to original, detected intervals and annotated intervals',
                    abruptness='uncertain', normal_content_damage='uncertain',
                    notes='SYNTHETIC HTTP TEST, NOT HUMAN FEEDBACK')

    def test_interval_feedback_preserves_absolute_answer(self):
        payload = self.interval_payload()
        status, body = self.request('POST', '/api/feedback/interval', payload)
        self.assertEqual(status, 201)
        receipt = json.loads(body)
        self.assertTrue(receipt['file'].startswith('interval-'))
        self.assertEqual(json.loads((self.destination / receipt['file']).read_text()), payload)

    def test_interval_rejects_relative_answer_and_old_schema(self):
        payload = self.interval_payload()
        for bad in ({**payload, 'abruptness': 'same'}, {**payload, 'schema': 'hearlo-fade-listening-v1'},
                    {**payload, 'confirmation_method': ''}, {**payload, 'package_sha256': 'wrong'}):
            self.assertEqual(self.request('POST', '/api/feedback/interval', bad)[0], 400)
        self.assertFalse(self.destination.exists())

    def test_page_embeds_exact_feedback_package(self):
        for kind,folder in [('smooth','strong-fade-ab-v1'),('continuous','continuous-fade-ab-v1'),('interval','interval-fade-v1'),('factors','envelope-factors-v1'),('context','context-transition-v1')]:
            manifest=json.loads((ROOT/'build/review'/folder/'portable-package.json').read_text())
            status,body=self.request('GET',f'/{kind}.html')
            self.assertEqual(status,200)
            page=body.decode()
            embedded=json.loads(re.search(r'const packageInfo=(.*);',page).group(1))
            package_id=json.loads(re.search(r'const packageId=(.*);',page).group(1))
            self.assertEqual(embedded,manifest['package'])
            self.assertEqual(package_id,manifest['package_sha256'])

    def factor_payload(self):
        manifest=json.loads((ROOT/'build/review/envelope-factors-v1/portable-package.json').read_text())
        return dict(schema='hearlo-envelope-factor-listening-v1',package_sha256=manifest['package_sha256'],
            package=manifest['package'],recorded_at='2026-11-04T00:00:00Z',
            confirmation_method='Reviewer listened to original and both processed factor variants',
            updates=[dict(variant_id=v['id'],abruptness='uncertain',filler_reduced='uncertain',normal_content_damage='uncertain',
                          notes='SYNTHETIC HTTP TEST, NOT HUMAN FEEDBACK') for v in manifest['package']['variants']])

    def test_factor_feedback_saves_both_independent_answers(self):
        payload=self.factor_payload()
        status,body=self.request('POST','/api/feedback/factors',payload)
        self.assertEqual(status,201)
        receipt=json.loads(body);self.assertEqual(receipt['count'],2)
        self.assertEqual(json.loads((self.destination/receipt['file']).read_text()),payload)
        status,body=self.request('GET','/factors.html')
        self.assertEqual(status,200)
        self.assertNotIn(b'/portable_review.js',body)
        self.assertNotIn(b'createObjectURL',body)

    def test_factor_missing_or_repeated_variant_is_rejected(self):
        payload=self.factor_payload()
        for rows in (payload['updates'][:1],[payload['updates'][0]]*2,
                     [{**payload['updates'][0],'filler_reduced':''},payload['updates'][1]]):
            self.assertEqual(self.request('POST','/api/feedback/factors',{**payload,'updates':rows})[0],400)
        self.assertFalse(self.destination.exists())

    def test_context_uses_separate_package_and_saves_two_answers(self):
        payload=self.factor_payload()
        self.assertEqual(self.request('POST','/api/feedback/context',payload)[0],400)
        manifest=json.loads((ROOT/'build/review/context-transition-v1/portable-package.json').read_text())
        payload.update(package_sha256=manifest['package_sha256'],package=manifest['package'])
        for row,variant in zip(payload['updates'],manifest['package']['variants']):row['variant_id']=variant['id']
        status,body=self.request('POST','/api/feedback/context',payload)
        self.assertEqual(status,201);receipt=json.loads(body);self.assertEqual(receipt['count'],2)
        self.assertTrue(receipt['file'].startswith('context-'))
        self.assertEqual(json.loads((self.destination/receipt['file']).read_text()),payload)
        status,body=self.request('GET','/context.html')
        self.assertEqual(status,200);self.assertIn(b'/api/feedback/context',body)
        self.assertNotIn(b'/portable_review.js',body)


if __name__ == '__main__':
    unittest.main()
