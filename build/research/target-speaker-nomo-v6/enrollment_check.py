"""Rerun the same heard meeting with a 10s reference from the same solo turn."""
import subprocess
from time import perf_counter
import numpy as np
import soundfile as sf
from compare import EXT,HERE,CHUNK_MS,choose,inputs,model_session
import trial


def main():
    c,path,features,label=inputs('repeat')
    first,last=c['score']
    who,(a,b)=next(iter(c['references'].items()))
    marks,ids=label([a,a+10])
    assert marks[:,ids.index(who)].all() and (marks.sum(axis=1)==1).all()
    prefix=path.with_suffix('.ranged.flac')
    raw=subprocess.run(['ffmpeg','-v','error','-i',str(prefix),'-af','pan=mono|c0=c0','-t',str(a+10),
                        '-f','s16le','pipe:1'],check=True,capture_output=True).stdout
    assert len(raw)==(a+10)*32000
    x=np.frombuffer(raw,'<i2').astype(np.float32)/32768
    old,rate=sf.read(path,dtype='float32')
    assert np.array_equal(x[a*rate:b*rate],old[a*rate:b*rate])
    session=model_session()
    session.set_enrollment(x[a*rate:(a+10)*rate])
    hop=CHUNK_MS*rate//1000
    track=old[first*rate:last*rate+1280]
    scores=[];costs=[]
    for i in range(0,len(track)-hop+1,hop):
        t=perf_counter()
        scores.append(session.process_chunk(track[i:i+hop]))
        costs.append((perf_counter()-t)*1000)
    f=dict(np.load(features))
    wet,_,_,_=choose(np.array(scores),np.array(costs),f)
    base,_=trial.replay.route(f,0,'short_veto')
    result=dict(original_reference=[a,b],expanded_reference=[a,a+10],maximum_probability=max(scores),
                threshold_crossings=sum(p>=.85 for p in scores))
    marks,ids=label(c['score'])
    result['route']=trial.summary(wet,base,marks,ids,who,first)
    trial.save(HERE/'enrollment-10s-repeat.json',result)
    print('expanded reference',result['expanded_reference'],'max',result['maximum_probability'],
          'threshold crossings',result['threshold_crossings'],flush=True)

if __name__=='__main__':
    main()
