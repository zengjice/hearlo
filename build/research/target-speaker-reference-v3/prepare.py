"""Fetch only missing source bytes and extract a matched, disjoint reference per target."""
import concurrent.futures
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from embed import HERE, ASSETS, EXTRA, CONFIG, RATE, source
from replay import annotations, intervals

external=ASSETS.with_name('target-speaker-reference-v3')
external.mkdir(exist_ok=True)
mapping={}
for split in ('dev','repeat','new'):
    c=CONFIG[split]
    meeting=c['meeting']
    first,last=c['score']
    marks,ids=annotations(c,[0,900])
    chosen={}
    for person,(a,b) in c['references'].items():
        duration=(b-a)*100
        solo=(marks[:,ids.index(person)] & (marks.sum(1)==1)).copy()
        for left,right in ((first,last),(a,b)):
            solo[max(0,(left-5)*100):(right+5)*100]=False
        left,right=next((int(i),int(j)) for i,j in intervals(solo) if j-i>=duration+20)
        begin=(left+right-duration)//2
        assert solo[begin:begin+duration].all()
        chosen[person]={'original_centiseconds':[a*100,b*100],
                        'replacement_centiseconds':[begin,begin+duration],
                        'solo_span_centiseconds':[left,right]}
    mapping[split]=chosen
    print(split,chosen,flush=True)
(HERE/'registrations.json').write_text(json.dumps(mapping,indent=2)+'\n')

def fetch_range(args):
    directory,url,index=args
    mib=1024*1024; a=index*mib; b=a+mib-1
    dest=directory/f'{index}.bin'
    headers=directory/f'{index}.txt'
    for attempt in range(3):
        response=subprocess.run(['curl','-fsSL','--max-time','18','-D',str(headers),'--range',f'{a}-{b}',url+f'?hearlo_ref3={index}&try={attempt}','-o',str(dest)],capture_output=True)
        if response.returncode==0 and dest.stat().st_size==mib and re.search(fr'content-range: bytes {a}-{b}/',headers.read_text(),re.I):
            return dest
    raise RuntimeError(f'{index}: source range was unavailable')

for split,cases in mapping.items():
    c=CONFIG[split];name=c['meeting']
    prefix=next(source(split).parent.glob(name+'*.flac'))
    add={'dev':1,'repeat':10,'new':0}[split]
    first=prefix.stat().st_size//1048576
    assert prefix.stat().st_size%1048576==0
    url='https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/711b0da412cc91f52ad7be1d07fe4e639ae0a659/train_L/wav/'+name+'.flac'
    needed=max(row['replacement_centiseconds'][1] for row in cases.values())/100
    with tempfile.TemporaryDirectory(dir=external) as tmp:
        directory=Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            additional=list(pool.map(fetch_range,[(directory,url,i) for i in range(first,first+add)]))
        # Feed a contiguous prefix to the decoder; compare a decoded channel with the stored reference WAV.
        files='concat:'+'|'.join(map(str,[prefix]+additional)) if add else str(prefix)
        command=['ffmpeg','-nostdin','-v','error','-i',files,'-af','pan=mono|c0=c0','-t',str(needed),'-f','f32le','pipe:1']
        res=subprocess.run(command,capture_output=True,check=True)
        audio=np.frombuffer(res.stdout,dtype='<f4')
        assert len(audio)==round(needed*RATE), (split,len(audio),needed)
        for person,row in cases.items():
            a,b=np.array(row['original_centiseconds'])*160
            raw,_=sf.read(source(split),start=int(a),stop=int(b),dtype='float32')
            # The old 16-bit WAV may have been quantized from a wider source.
            err=float(np.max(np.abs(audio[a:b]-raw)))
            assert err<=1/32768+1e-7, (split,person,err)
            a,b=np.array(row['replacement_centiseconds'])*160
            chosen=audio[a:b]
            p=external/(split+'-'+person+'.wav')
            sf.write(p,chosen,RATE,subtype=sf.info(source(split)).subtype)
            row['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            row['source_overlap_check_max_abs_error']=err
            print('reference ready',split,person, flush=True)
(HERE/'registrations.json').write_text(json.dumps(mapping,indent=2)+'\n')
