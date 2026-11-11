import copy
import json
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from pathlib import Path

import meeting_review as m


class MeetingReviewTests(unittest.TestCase):
    def setUp(self):
        self.package = {'package_sha256': 'fixture', 'source_id': 'fixture', 'source_rate': 1000,
                        'source_frames': 2000, 'edge_uncertainty_samples': 20, 'role': 'adaptation_train_only',
                        'segments': [{'id': 'a', 'start': 0, 'end': 1000}, {'id': 'b', 'start': 1000, 'end': 2000}]}
        self.row = {'id': 'a', 'coverage': 'complete', 'listened': True,
                    'annotations': [{'id': 'x', 'start': 200, 'end': 500, 'label': 'weaken'}]}

    def payload(self, row=None):
        return {'schema': m.SCHEMA, 'package_sha256': 'fixture', 'updates': [row or self.row], 'training_gate': False}

    def at(self, result, frame):
        return next(r['label'] for r in result['ranges'] if r['start'] <= frame < r['end'])

    def test_unreviewed_machine_proposals_never_become_labels(self):
        row = {**self.row, 'coverage': 'unreviewed', 'listened': False}
        r = m.supervision(self.package, {'a': row})
        self.assertEqual(r['known_seconds'], {'weaken': 0, 'keep': 0, 'unknown': 2})

    def test_complete_means_background_keep_but_other_segment_unknown(self):
        r = m.supervision(self.package, {'a': self.row})
        self.assertEqual([self.at(r,x) for x in [100,190,210,230,480,490,530,1500]],
                         ['keep','unknown','unknown','weaken','unknown','unknown','keep','unknown'])
        self.assertFalse(r['all_segments_checked'])

    def test_partial_never_labels_background_negative(self):
        row = {**self.row, 'coverage': 'partial'}
        r = m.supervision(self.package, {'a': row})
        self.assertEqual(self.at(r,100), 'unknown')
        self.assertEqual(self.at(r,300), 'weaken')

    def test_selected_excerpts_leave_all_unshown_source_unknown(self):
        package=copy.deepcopy(self.package)
        package['segments']=[{'id':'a','start':100,'end':800},{'id':'b','start':1200,'end':1600}]
        r=m.supervision(package,{'a':self.row,'b':{'coverage':'complete','annotations':[]}})
        for frame in (0,99,800,1000,1600,1999):self.assertEqual(self.at(r,frame),'unknown')
        self.assertEqual(sum(x['end']-x['start'] for x in r['ranges']),2000)

    def test_unordered_segments_fail_explicitly(self):
        package=copy.deepcopy(self.package);package['segments'].reverse()
        with self.assertRaises(ValueError):m.supervision(package,{})

    def test_explicit_unknown_survives_complete_and_keep_is_supervised(self):
        row = copy.deepcopy(self.row)
        row['annotations'] += [{'id':'y','start':600,'end':700,'label':'unknown'},
                               {'id':'z','start':800,'end':900,'label':'keep'}]
        r = m.supervision(self.package, {'a': row})
        self.assertEqual(self.at(r,650),'unknown')
        self.assertEqual(self.at(r,850),'keep')

    def test_short_ranges_with_no_safe_interior_remain_unknown(self):
        row = copy.deepcopy(self.row);row['annotations'][0]['end']=230
        r=m.supervision(self.package,{'a':row})
        self.assertEqual(self.at(r,215),'unknown')

    def test_validation_rejects_overlap_and_wrong_ownership(self):
        for other in [{'id':'y','start':400,'end':600,'label':'keep'},
                      {'id':'y','start':950,'end':1050,'label':'keep'}]:
            row=copy.deepcopy(self.row);row['annotations'].append(other)
            with self.assertRaises(ValueError):m.validate(self.payload(row),self.package)

    def test_confirmation_needs_listening_and_cannot_enable_training(self):
        row={**self.row,'listened':False}
        with self.assertRaises(ValueError):m.validate(self.payload(row),self.package)
        payload=self.payload();payload['training_gate']=True
        with self.assertRaises(ValueError):m.validate(payload,self.package)

    def test_saved_edits_revoke_old_confirmation_and_keep_other_segments(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            def save(payload):
                raw=(json.dumps(payload,ensure_ascii=False,indent=2)+'\n').encode()
                (folder/f'meeting-{m.digest(raw)}.json').write_bytes(raw)
            second={'id':'b','coverage':'complete','listened':True,'annotations':[]}
            p=self.payload();p['updates'].append(second);save(p)
            edited={**self.row,'coverage':'unreviewed','listened':False};save(self.payload(edited))
            state=m.saved_state(folder,self.package)
            self.assertEqual(state['a']['coverage'],'unreviewed');self.assertEqual(state['b']['coverage'],'complete')
            self.assertEqual(self.at(m.supervision(self.package,state),300),'unknown')

    def test_http_saves_only_to_fixture_and_rejects_bad_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            server=m.make_server(m.ROOT,folder,0,pages={'meeting':{'html':b'fixture','package':self.package,'validate':m.validate}})
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            url=f'http://127.0.0.1:{server.server_port}'
            try:
                body=json.dumps(self.payload()).encode()
                for origin,status in [('http://outside.invalid',403),(url,201)]:
                    request=urllib.request.Request(url+'/api/feedback/meeting',body,headers={'Content-Type':'application/json','X-Hearlo-Review':'1','Origin':origin})
                    try:
                        with urllib.request.urlopen(request) as response:code=response.status
                    except urllib.error.HTTPError as error:code=error.code
                    self.assertEqual(code,status)
                state=m.saved_state(folder,self.package);self.assertEqual(state['a']['coverage'],'complete')
                self.assertEqual(len(list(folder.glob('meeting-*.json'))),1)
            finally:server.shutdown();server.server_close();thread.join()


if __name__ == '__main__':unittest.main()
