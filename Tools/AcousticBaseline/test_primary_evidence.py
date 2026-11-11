"""Synthetic join checks; no feedback file or audio is produced."""
from copy import deepcopy
import unittest

from primary_evidence import merge_primary_evidence


class PrimaryEvidenceTests(unittest.TestCase):
    def fixture(self):
        return {'source_id':'SYNTHETIC-TEST-ONLY','listened':True,
                'original_confirmation_method':'Reviewer confirms listening to original and chosen interval with adjacent audio',
                'raw_feedback_sha256':'a'*64,'clip_sha256':'b'*64,'source_sha256':'c'*64,
                'selected_samples':[10,20],'source_samples':[110,120],
                'usage':'filler','overlap':'no','scope':'target_sound',
                'safe_action':1,'safe_reason':'confirmed_safe_filler','sound_identity':None,'pool_label':-100,
                'training_gate':False,'quality_accepted':False,'crosscheck_verified':False,
                'requires_crosscheck':True}

    def test_addition_keeps_original_data_and_unknown_identity(self):
        row=self.fixture();before=deepcopy(row);current={('fixture','unanswered'):None}
        joined=merge_primary_evidence(current,[row],package_id='fixture')
        self.assertEqual(current,{('fixture','unanswered'):None})
        self.assertEqual(row,before)
        value=joined['fixture',row['source_id']]
        self.assertTrue(value['requires_crosscheck'])
        self.assertFalse(value['crosscheck_verified'])
        self.assertIsNone(value['sound_identity'])
        value['selected_samples'][0]=5
        self.assertEqual(row['selected_samples'],[10,20])

    def test_existing_confirmation_cannot_be_silently_replaced(self):
        row=self.fixture();joined=merge_primary_evidence({},[row],package_id='fixture')
        changed=deepcopy(row);changed['selected_samples']=[11,21]
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            merge_primary_evidence(joined,[changed],package_id='fixture')

    def test_missing_proof_or_qualification_upgrade_rejected(self):
        for update in ({'listened':False},{'raw_feedback_sha256':''},{'training_gate':True},
                       {'sound_identity':'e'},{'safe_action':0}):
            row=self.fixture();row.update(update)
            with self.subTest(update=update),self.assertRaises(ValueError):
                merge_primary_evidence({},[row],package_id='fixture')

    def test_invalid_source_interval_does_not_enter_index(self):
        row=self.fixture();row['source_samples']=[110,121]
        with self.assertRaises(ValueError):merge_primary_evidence({},[row],package_id='fixture')


if __name__=='__main__':unittest.main()
