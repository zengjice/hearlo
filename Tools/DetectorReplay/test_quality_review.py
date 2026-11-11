import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

from quality_review import REVIEW_FIELDS, SOURCE_FIELDS, digest, source_fields, validate_package, validate_row


def example():
    item = dict(item_id='01', language='en', file='audio/01-en.wav', hint_text='uh',
                character='uh', character_offset='', first_sample=7, last_sample_exclusive=88207,
                sample_rate=44100, source_start=.5, source_end=1.0, source_id='train.A.words1',
                recording='train', speaker='A', group='train_group')
    return item, dict(source_fields(item), **dict.fromkeys(REVIEW_FIELDS, ''))


def complete(row):
    return dict(row, **dict(review_usage='filler', review_start_clip_sec='0.5',
                          review_end_clip_sec='1.0', review_overlap='no', reviewer='synthetic-test',
                          crosscheck_needed='no'))


class ReviewRowTests(unittest.TestCase):
    def setUp(self):
        self.item, self.row = example()

    def test_blank_is_pending_without_evidence(self):
        result = validate_row(self.row, self.item)
        self.assertEqual(result['status'], 'pending')
        self.assertEqual(result['evidence'], 'none')
        self.assertFalse(result['primary_annotation_complete'])
        self.assertFalse(result['isolated_default_filler_candidate'])

    def test_complete_positive_uses_exact_sample_origin(self):
        result = validate_row(complete(self.row), self.item)
        self.assertTrue(result['isolated_default_filler_candidate'])
        self.assertEqual(result['start_source_seconds'], 7/44100+.5)
        self.assertNotEqual(result['start_source_seconds'], float(self.row['clip_origin_sec'])+.5)
        self.assertFalse(result['crosscheck_verified'])

    def test_notes_or_partial_boundary_stay_incomplete(self):
        for changes in [dict(notes='need more context'), dict(review_usage='filler'),
                        dict(review_usage='filler', review_start_clip_sec='.5')]:
            with self.subTest(changes=changes):
                result = validate_row(dict(self.row, **changes), self.item)
                self.assertEqual(result['status'], 'incomplete')
                self.assertFalse(result['isolated_default_filler_candidate'])

    def test_uncertain_overlap_and_crosscheck_never_become_positive(self):
        for changes, status in [(dict(review_overlap='yes'), 'primary_reviewed'),
                                (dict(review_overlap='uncertain', notes='voices overlap'), 'uncertain'),
                                (dict(review_usage='uncertain', notes='usage unclear'), 'uncertain'),
                                (dict(crosscheck_needed='yes', notes='boundary unclear'), 'needs_crosscheck')]:
            with self.subTest(changes=changes):
                row = complete(self.row); row.update(changes)
                result = validate_row(row, self.item)
                self.assertEqual(result['status'], status)
                self.assertFalse(result['isolated_default_filler_candidate'])

    def test_crosscheck_without_reason_is_incomplete(self):
        row = complete(self.row); row['crosscheck_needed']='yes'
        result = validate_row(row, self.item)
        self.assertEqual(result['status'],'incomplete')
        self.assertIn('notes',result['missing_fields'])

    def test_protected_usage_does_not_label_whole_clip(self):
        for usage in ['semantic','backchannel','non_target']:
            row=complete(self.row);row['review_usage']=usage
            if usage!='semantic':
                row['review_start_clip_sec']=row['review_end_clip_sec']=''
            result=validate_row(row,self.item)
            self.assertEqual(result['status'],'primary_reviewed')
            self.assertFalse(result['isolated_default_filler_candidate'])
            if usage!='semantic':
                self.assertIsNone(result['start_source_seconds'])
                self.assertIsNone(result['end_source_seconds'])

    def test_default_target_scope_respects_language(self):
        for language, character, eligible in [('zh','呃',True),('zh','额',True),
                                               ('zh','嗯',False),('en','like',False)]:
            item=dict(self.item,language=language,character=character)
            row=complete(dict(source_fields(item),**dict.fromkeys(REVIEW_FIELDS,'')))
            self.assertEqual(validate_row(row,item)['isolated_default_filler_candidate'],eligible)

    def test_invalid_numbers_or_original_recording_time_rejected(self):
        for value in ['nan','inf','-0.01','1076.6','wrong']:
            row=complete(self.row);row['review_start_clip_sec']=value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_row(row,self.item)
        row=complete(self.row);row['review_end_clip_sec']='0.4'
        with self.assertRaises(ValueError):
            validate_row(row,self.item)

    def test_source_column_and_invalid_enum_rejected(self):
        for key,value in [('clip_origin_sec','100'),('hint_text','different'),('review_usage','yes')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_row(dict(self.row,**{key:value}),self.item)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.package=self.root/'package';self.package.mkdir()
        self.source=self.root/'source.wav';self.clip=self.package/'clip.wav'
        pcm=b'\x01\x00'*12000
        for path,data in [(self.source,pcm),(self.clip,pcm[2000:15000])]:
            with wave.open(str(path),'wb') as wav:
                wav.setparams((1,2,1000,0,'NONE','not compressed'));wav.writeframes(data)
        selected=dict(language='en',source_id='train.A.1',recording='train',speaker='A',
                      group='train',stratum='candidate',audio_file=str(self.source),
                      source_sha256=digest(self.source),source_start=4,source_end=4.5,
                      hint_text='uh',character='uh',character_offset='')
        self.item=dict(selected,item_id='01',file='clip.wav',first_sample=1000,
                       last_sample_exclusive=7500,sample_rate=1000,channels=1,sha256=digest(self.clip))
        (self.package/'plan.json').write_text(json.dumps(dict(selected=[selected],context_seconds=3)))
        self.manifest=dict(items=1,items_manifest=[self.item])
        (self.package/'manifest.json').write_text(json.dumps(self.manifest))
        self.row=dict(source_fields(self.item),**dict.fromkeys(REVIEW_FIELDS,''))
        self.write_rows([self.row])

    def write_rows(self, rows):
        with (self.package/'review.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=SOURCE_FIELDS+REVIEW_FIELDS)
            writer.writeheader();writer.writerows(rows)

    def test_valid_package_and_human_progress_do_not_mutate_inputs(self):
        self.write_rows([complete(self.row)])
        before={p:digest(p) for p in self.root.rglob('*') if p.is_file()}
        result=validate_package(self.package,self.root)
        self.assertEqual(result['status_counts'],{'primary_reviewed':1})
        self.assertEqual(result['isolated_default_filler_candidates'],1)
        self.assertFalse(result['training_gate'])
        self.assertEqual(before,{p:digest(p) for p in before})

    def test_corrupt_pcm_rejected_even_if_manifest_hash_changed(self):
        data=bytearray(self.clip.read_bytes());data[-1]^=1;self.clip.write_bytes(data)
        self.item['sha256']=digest(self.clip)
        (self.package/'manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError,'PCM differs'):
            validate_package(self.package,self.root)

    def test_changed_manifest_source_rejected(self):
        self.item['source_id']='other'
        (self.package/'manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError,'frozen selection'):
            validate_package(self.package,self.root)

    def test_duplicate_source_not_counted_as_two_candidates(self):
        self.manifest['items']=2
        self.manifest['items_manifest'].append(dict(self.item,item_id='02'))
        (self.package/'manifest.json').write_text(json.dumps(self.manifest))
        path=self.package/'plan.json';plan=json.loads(path.read_text())
        plan['selected']*=2;path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError,'Duplicate source candidate'):
            validate_package(self.package,self.root)

    def test_missing_duplicate_and_extra_csv_cells_rejected(self):
        for rows in [[],[self.row,self.row]]:
            self.write_rows(rows)
            with self.assertRaisesRegex(ValueError,'rows missing'):
                validate_package(self.package,self.root)
        self.write_rows([self.row])
        p=self.package/'review.csv';p.write_text(p.read_text(encoding='utf-8-sig').rstrip()+',extra\n')
        with self.assertRaisesRegex(ValueError,'extra cells'):
            validate_package(self.package,self.root)

    def test_cli_cannot_overwrite_review_sheet(self):
        sheet=self.package/'review.csv';before=digest(sheet)
        completed=subprocess.run([sys.executable,str(Path(__file__).with_name('quality_review.py')),
                                  '--review',str(self.package),'--output',str(sheet)],capture_output=True,text=True)
        self.assertNotEqual(completed.returncode,0)
        self.assertIn('must not replace review inputs',completed.stderr)
        self.assertEqual(digest(sheet),before)


if __name__=='__main__':
    unittest.main()
