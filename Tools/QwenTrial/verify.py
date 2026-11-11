"""Native port regression on fixed public PCM: frontend, clock, decisions, resets."""
from pathlib import Path
import importlib.util, json, subprocess, sys, time
import numpy as np
import torch
from scipy.special import expit
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT/'build/research'
sys.path.insert(0,str(BASE/'qwen3-asr-bounded-prefix-quality-v1'))
import common as c, batch, data
OUT=ROOT/'build/reports/dual-model-build9-v1';MODEL=ROOT/'build/models/qwen-metal-trial-v1'
PROBE=ROOT/'build/gravtice-dual-model-trial-b9/Detector/Qwen/qwen-native-probe'
torch.set_num_threads(1)
extractor=Qwen3ASRFeatureExtractor.from_dict(c.read(c.ASSETS/'processor_config.json')['feature_extractor'])
rng=np.random.default_rng(42);checks=[]
for length in [1600,8000,8160,16000,16320,32000]:
    pcm=np.rint(rng.normal(0,.05,length).astype('float32')*32768)/32768
    pcm.astype('<f4').tofile(OUT/'frontend-input.f32')
    subprocess.run([str(PROBE),'frontend',str(MODEL),str(OUT/'frontend-input.f32'),str(OUT/'frontend-output.f32')],check=True)
    expected=extractor(pcm,sampling_rate=16000,padding=True,truncation=False,return_attention_mask=True,n_window=50,return_tensors='pt')['input_features'][0].numpy()
    actual=np.fromfile(OUT/'frontend-output.f32','<f4').reshape(expected.shape)
    delta=float(np.abs(actual-expected).max());np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=3e-5)
    checks.append({'samples':length,'max_abs':delta})
print('frontend',checks,flush=True)
module=c.module('native_product_reference',c.SOURCE/'tail_model.py')
audio,_=module.load_audio(c.ASSETS)
head=module.TailHead().eval().requires_grad_(False)
with np.load(c.FIT/'model.npz') as state:head.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
items={r['id']:r for r in c.read(BASE/'qwen3-asr-bounded-prefix-quality-v1/Train-data.json')['rows']}
results=[]
for key,limit in [(2,89280),(210,40000)]:
    # This is one immutable causal AnalysisFeed stream, not the old offline upsampler's changing tail.
    pcm=data.quantized(items[key])[:limit].astype('float32')/32768
    path=OUT/f'train-{key}.f32';pcm.tofile(path)
    with (OUT/f'native-{key}.log').open('w') as log:
        subprocess.run([str(PROBE),'reset',str(MODEL),str(path),str(OUT/f'native-{key}.csv')],stdout=log,stderr=log,check=True)
    observed=np.loadtxt(OUT/f'native-{key}.csv',delimiter=',',ndmin=2)
    first=observed[observed[:,0]==0];second=observed[observed[:,0]==1]
    np.testing.assert_array_equal(first[:,:5][:,1:],second[:,:5][:,1:])
    active=first[:,4]==1
    np.testing.assert_array_equal(first[active,5:7]+100000,second[active,5:7])
    cache={};references=[]
    def encode(x):
        inputs=batch.frontend.extract(np.rint(x*32768).astype(np.int32),extractor)
        with torch.inference_mode():return audio(inputs).numpy().copy()
    for end,frames in batch.queries(len(pcm)):
        block=(end-1)//32000
        for k in range(max(0,block-2),block):
            if k not in cache:cache[k]=encode(pcm[k*32000:(k+1)*32000])
        current=encode(pcm[block*32000:end])
        if end%32000==0:cache[block]=current
        seq,index=batch.head_input(current,end,frames,lambda k:cache[k].T)
        with torch.inference_mode():logits=head(torch.from_numpy(seq[None]))['action'].numpy().reshape(-1,2)[index]
        probabilities=expit(logits[...,1].astype(float)-logits[...,0]).min(1)
        references.extend((end,frame,p) for frame,p in zip(frames,probabilities))
    refs=np.array(references)
    np.testing.assert_array_equal(first[:,1:3],refs[:,:2])
    decisions=refs[:,2]>=0.005040474721221557
    np.testing.assert_array_equal(first[:,4].astype(bool),decisions)
    unique=np.unique(first[:,1],return_index=True)[1]
    row={'id':key,'cells':len(first),'commands':int(active.sum()),'decision_mismatches':int(np.count_nonzero(first[:,4]!=decisions)), 'max_probability_difference':float(np.max(np.abs(first[:,3]-refs[:,2]))),'native_query_p95_ms':float(np.percentile(first[unique,7],95)/1000),'native_query_max_ms':float(first[:,7].max()/1000),'reset_exact':True}
    results.append(row);print(row,flush=True)
(OUT/'native-parity.json').write_text(json.dumps({'frontend':checks,'stream':results,'passed':True,'quality_evaluation':False,'physical_latency_measured':False},indent=2)+'\n')
