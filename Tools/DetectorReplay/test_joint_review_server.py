import copy
import csv
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest
import wave

from joint_review_server import PACKAGES, SCHEMA, load_packages, make_server, save_feedback, validate_feedback
from review_schema import IMMUTABLE_FIELDS, REVIEW_FIELDS, immutable_digest


def fixture(root):
    for name in PACKAGES:
        directory = root / name
        (directory / 'audio').mkdir(parents=True)
        wav = directory / 'audio/fixture.wav'
        with wave.open(str(wav), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            stream.writeframes(b'\x00\x00' * 16000)
        row = dict.fromkeys(IMMUTABLE_FIELDS + REVIEW_FIELDS, '')
        row.update(candidate_id='fixture.1', clip='audio/fixture.wav', recording='fixture', speaker='fixture',
                   clip_start='80', clip_end='81', utterance_start='80', utterance_end='81',
                   text='测试材料，不是真实复核', character='测', character_offset='0', candidate_kind='fixture')
        with (directory / 'review.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=IMMUTABLE_FIELDS + REVIEW_FIELDS)
            writer.writeheader(); writer.writerow(row)
        source = {'review_rows':1, 'immutable_rows_sha256':immutable_digest([row]),
                  'clips':[{'file':'audio/fixture.wav','sha256':hashlib.sha256(wav.read_bytes()).hexdigest(), 'first_sample':1280000}]}
        (directory / 'source.json').write_text(json.dumps(source))


def payload(packages):
    return {'schema':SCHEMA, 'reviewer':'TEST ONLY', 'confirmed':True,
            'packages':[{'id':packages[0]['id'], 'package_sha256':packages[0]['package_sha256'], 'updates':[
                {'candidate_id':'fixture.1', 'listened':True, 'usage':'filler', 'overlap':'no',
                 'start_sample':1600, 'end_sample':3200, 'scope':'target_sound', 'sound_identity':'', 'notes':''}]}]}


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)
        self.packages, _ = load_packages(self.root)
        self.payload = payload(self.packages)

    def test_original_coordinates_and_unknown_sound_stay_separate(self):
        result = validate_feedback(self.payload, self.packages)
        update = result['packages'][0]['updates'][0]
        self.assertEqual(update['source_samples'], [1281600, 1283200])
        self.assertEqual(update['source_seconds'], [80.1, 80.2])
        self.assertEqual(update['selected_samples'], [1600,3200])
        self.assertEqual(update['sound_identity'], '')
        self.assertFalse(result['training_gate'])
        self.assertFalse(result['quality_accepted'])

    def test_partial_listening_does_not_invent_boundaries(self):
        entry = self.payload['packages'][0]['updates'][0]
        entry.update(start_sample=None, end_sample=None, scope='')
        result = validate_feedback(self.payload,self.packages)['packages'][0]['updates'][0]
        self.assertEqual(result['usage'], 'filler')
        self.assertEqual(result['status'], 'needs_boundary')
        self.assertIsNone(result['source_samples'])
        entry.update(usage='uncertain', overlap='uncertain')
        self.assertEqual(validate_feedback(self.payload,self.packages)['packages'][0]['updates'][0]['status'], 'needs_review')

    def test_reject_invalid_boundaries(self):
        for start,end in [(None,3200),(-1,3200),(3200,1600),(0,16001),(float('nan'),3200),(True,3200),(1.5,3200)]:
            bad=copy.deepcopy(self.payload)
            bad['packages'][0]['updates'][0].update(start_sample=start,end_sample=end)
            with self.subTest(start=start,end=end), self.assertRaises(ValueError):
                validate_feedback(bad,self.packages)

    def test_reject_unheard_unknown_stale_or_duplicate(self):
        for field,value in [('listened',False),('usage',''),('overlap',''),('scope',''),('sound_identity','from_transcript')]:
            bad=copy.deepcopy(self.payload)
            bad['packages'][0]['updates'][0][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError): validate_feedback(bad,self.packages)
        for change in ('version','unknown','duplicate','reviewer'):
            bad=copy.deepcopy(self.payload)
            if change=='version': bad['packages'][0]['package_sha256']='stale'
            if change=='unknown': bad['packages'][0]['updates'][0]['candidate_id']='missing'
            if change=='duplicate': bad['packages'][0]['updates']*=2
            if change=='reviewer': bad['reviewer']=''
            with self.subTest(change=change), self.assertRaises(ValueError): validate_feedback(bad,self.packages)

    def test_save_is_append_only_and_preserves_sources(self):
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result=validate_feedback(self.payload,self.packages)
        destination=self.root/'feedback'
        first=save_feedback(result,destination);second=save_feedback(result,destination)
        self.assertNotEqual(first,second)
        self.assertEqual(json.loads((destination/first).read_text()),result)
        for p,data in before.items(): self.assertEqual(p.read_bytes(),data)

    def test_detect_changed_source_or_audio(self):
        directory=self.root/next(iter(PACKAGES))
        (directory/'audio/fixture.wav').write_bytes(b'changed')
        with self.assertRaises(ValueError): load_packages(self.root)

    def test_http_save_and_origin_rejection(self):
        server=make_server(self.root,self.root/'feedback',0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        connection=HTTPConnection('127.0.0.1',server.server_port)
        self.addCleanup(connection.close)
        connection.request('GET','/api/packages');response=connection.getresponse()
        self.assertEqual(response.status,200);self.assertEqual(len(json.loads(response.read())['packages']),2)
        body=json.dumps(self.payload)
        headers={'Content-Type':'application/json','Origin':f'http://127.0.0.1:{server.server_port}','X-Hearlo-Review':'1'}
        connection.request('POST','/api/feedback',body,headers);response=connection.getresponse()
        self.assertEqual(response.status,201);receipt=json.loads(response.read())
        self.assertEqual(receipt['count'],1)
        self.assertTrue((self.root/'feedback'/receipt['file']).is_file())
        headers['Origin']='http://elsewhere.invalid'
        connection.request('POST','/api/feedback',body,headers);response=connection.getresponse()
        self.assertEqual(response.status,403);response.read()
        connection.request('GET','/../../README.md');response=connection.getresponse()
        self.assertEqual(response.status,404);response.read()


if __name__=='__main__': unittest.main()
