"""Check prototype behavior and source integrity without new inference."""
import json
import numpy as np
import experiment as e


def main():
    protocol = e.read(e.HERE/'protocol.json')
    result = e.read(e.HERE/'results.json')
    config = protocol['config']
    pcm = np.zeros(16000)
    pcm[4000:7200] = .1*np.sin(2*np.pi*200*np.arange(3200)/16000)
    detected = e.tail_proposal(pcm,[4000,5600],None,config)
    assert detected['energy_end_sample']==7200
    guarded = e.tail_proposal(pcm,[4000,5600],6400,config)
    assert guarded['guarded_end_sample']==5600
    assert guarded['guarded_status']=='next_word_guard_rejects_extension'
    pcm[4000:12000] = .1*np.sin(2*np.pi*200*np.arange(8000)/16000)
    continuous = e.tail_proposal(pcm,[4000,5600],None,config)
    assert continuous['energy_end_sample']==5600 and continuous['energy_status']=='no_quiet_patch_within_limit'
    assert e.tail_proposal(np.zeros(16000),[4000,5600],None,config)['energy_end_sample']==5600
    original = e.read(protocol['source_feedback'])
    by_id={u['candidate_id']:u for u in original['updates']}
    for row in result['rows']:
        raw=by_id[row['candidate_id']]
        assert raw['selected_samples']==row['primary_samples'] and raw['machine_proposed_samples']==row['machine_samples']
        assert row['primary_end_adjustment_ms']==(raw['selected_samples'][1]-raw['machine_proposed_samples'][1])/16
        for key in ['energy_end_sample','guarded_end_sample']:
            assert row['machine_samples'][1]<=row[key]<=row['machine_samples'][1]+config['max_extension_samples']
    assert len(result['rows'])==20 and result['ends_extended']==13 and result['ends_unchanged']==7
    assert result['all_starts_unchanged'] and result['extension_median_ms']==60
    assert result['summaries']['energy_only']['overshoots_over_20ms']==[6,7,12,18]
    assert result['summaries']['energy_with_next_word_guard']['overshoots_over_20ms']==[7,18]
    for path,expected in protocol['input_sha256'].items(): assert e.review.digest(path)==expected,path
    summary={'primary_feedback_rows_verified':20,'fixed_synthetic_checks':4,'source_files_unchanged':len(protocol['input_sha256']),
             'automatic_rule_stopped':True,'review_package_changed':False,'neural_calls':0,'training_gate':False}
    (e.HERE/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
