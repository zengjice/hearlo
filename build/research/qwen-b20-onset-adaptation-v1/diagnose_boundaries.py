import numpy as np
import soundfile as sf
import common as c

def spans(mask):return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8))).reshape(-1,2)

def main():
    result=c.read(c.HERE/'train-evaluation.json')
    assert not result['passed'] and not result['checks']['boundary_growth_limited']
    replay=c.module('onset_boundary_gain',c.ROOT/'build/reports/continuous-mute-build21-v1/verify_gain.py')
    lib=replay.library('gravtice-continuous-mute-b21')
    baseline,_=replay.replay(lib,c.read(c.RESEARCH/'continuation-commands.json')['candidate'],5561280)
    candidate=np.fromfile(c.OUT/'candidate-gain48.f32',dtype='<f4')
    reproduced,_=replay.replay(lib,c.read(c.HERE/'candidate-commands.json'),5561280)
    assert np.array_equal(candidate,reproduced)
    src=c.ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav'
    assert c.sha(src)=='4b9a37323082e35c9fa2b32208994fffa2083f8af053830f3148c79f12f56b5f'
    audio,rate=sf.read(src,dtype='float32',always_2d=True);assert rate==48000
    out=audio*candidate[:,None];path=c.OUT/'candidate.wav';assert not path.exists()
    sf.write(path,out,rate,subtype='FLOAT');reread,sr=sf.read(path,dtype='float32',always_2d=True)
    assert sr==rate and np.array_equal(reread,out)
    added=(candidate<=10**(-6/20))&(baseline>10**(-6/20))
    target_mask=np.zeros(len(candidate),bool);rows=[];clips=[]
    folder=c.OUT/'clips';folder.mkdir(exist_ok=False)
    for index,t in enumerate(c.targets(),1):
        a,b=t['start'],t['end'];target_mask[a:b]=True;parts={}
        for name,lo,hi in [('before',a-9600,a),('after',b,b+9600)]:
            parts[name]={'new_deep_ms':int(added[lo:hi].sum())/48,
                'new_deep_ranges_sec':[[float((lo+x)/48000),float((lo+y)/48000)] for x,y in spans(added[lo:hi])]}
        rows.append({'id':t['id'],**parts})
        if index<=2:
            start,end=a-72000,b+72000;hashes={}
            for name,pcm in [('original',audio),('baseline',audio*baseline[:,None]),('candidate',out)]:
                file=folder/f'{index}-{name}.wav';sf.write(file,pcm[start:end],rate,subtype='FLOAT');hashes[name]=c.sha(file)
            clips.append({'id':str(index),'source_start_sec':start/48000,'duration_sec':(end-start)/48000,
                'target_start_sec':1.5,'target_end_sec':(b-start)/48000,'audio_sha256':hashes,
                'new_outside_ms':sum(p['new_deep_ms'] for p in parts.values())})
    diagnosis={'passed_native_gain_roundtrip':True,'by_target':rows,'new_deep_within_reviewed_targets_ms':int((added&target_mask).sum())/48,
        'new_deep_outside_reviewed_targets_ms':int((added&~target_mask).sum())/48,
        'scope':'Outside reviewed targets is UNKNOWN, not proven normal speech; no threshold/checkpoint rerun',
        'candidate_model_sha256':c.sha(c.HERE/'model.npz'),'frozen_gate_failed':True,'Dev_run':False,'deployment_exported':False}
    c.save('boundary-diagnosis.json',diagnosis)
    manifest={'schema':'hearlo-onset-boundary-audition-v1','clips':clips,'duration_sec':115.86,
        'source_sha256':c.sha(src),'source_zip_sha256':'a040df5d13c57372c4926bd96f1c60dc2bb37215b73e06cc1bcd22ca9500906e',
        'model_sha256':c.sha(c.HERE/'model.npz'),'candidate_audio_sha256':c.sha(path),
        'baseline_audio_sha256':c.sha(c.RESEARCH/'data/candidate.wav'),
        'purpose':'Diagnose whether the failed unknown-boundary growth affects normal words; not product acceptance',
        'trained_on_this_source':True,'independent_blind_evaluation':False,'training_gate_passed':False,'product_changed':False}
    c.save('listening.json',manifest)
    print(c.json.dumps(diagnosis,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
