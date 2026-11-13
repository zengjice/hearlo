from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
THRESHOLD=0.005040474721221557
ORIGINAL=ROOT/'build/research/qwen3-asr-new-primary-replay-v1/model.npz'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def save(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def model(path=ORIGINAL):
    source=ROOT/'build/research/qwen3-asr-tail20-preflight-v1/tail_model.py'
    spec=importlib.util.spec_from_file_location('meeting_action_head',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    head=module.TailHead().eval()
    with np.load(path) as state:head.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
    head.pool.requires_grad_(False)
    assert sum(x.numel() for x in head.parameters() if x.requires_grad)==143048
    return head


class Cache:
    def __init__(self,key):
        self.path=HERE/'native'/key
        self.rows=np.loadtxt(self.path/'queries.csv',delimiter=',',ndmin=2)
        assert self.rows.shape[1]==15
        self.ids=self.rows[:,0].astype(np.int64)
        self.calls=np.unique(self.ids,return_index=True)[1]
        assert np.array_equal(self.rows[self.calls,0],np.arange(len(self.calls)))
        self.meta=self.rows[self.calls,:5].astype(np.int64)
        self.features=np.memmap(self.path/'features.f32',dtype='<f4',mode='r')
        assert self.meta[-1,4]+self.meta[-1,3]*1024==len(self.features)
        assert np.all(self.meta[:,3]<=40)
        self.width=int(self.meta[:,3].max())

    def batch(self,indices):
        output=np.zeros((len(indices),1024,self.width),np.float32)
        for n,i in enumerate(indices):
            _,end,first,width,offset=self.meta[i]
            output[n,:,:width]=self.features[offset:offset+1024*width].reshape(1024,width)
        return torch.from_numpy(output)

    def labels(self,cells):
        labels=np.full((len(self.calls),self.width*4),-100,np.int64)
        for row in self.rows:
            call,cell=int(row[0]),int(row[5])
            for index,k in zip(row[6:9].astype(int),range(cell-2,cell+1)):
                assert labels[call,index] in (-100,int(cells[k]))
                labels[call,index]=cells[k]
        return labels

    def evaluate(self,head):
        values=np.empty((len(self.calls),self.width*4,2),np.float32)
        with torch.inference_mode():
            for start in range(0,len(self.calls),32):
                indices=np.arange(start,min(len(self.calls),start+32))
                values[indices]=head(self.batch(indices))['action'].numpy().reshape(len(indices),-1,2)
        return values[self.ids[:,None],self.rows[:,6:9].astype(int)]


def probabilities(logits):
    difference=logits[...,1].astype(float)-logits[...,0]
    return np.exp(-np.logaddexp(0,-difference)).min(axis=1)


def prediction(cache,logits,count):
    mask=np.zeros(count,bool)
    for cell in cache.rows[probabilities(logits)>=THRESHOLD,5].astype(int):
        a,b=max(0,(cell-2)*960-96),cell*960-96
        mask[a:min(b,count)]=True
    return mask


def meeting_score(cache,logits):
    supervision=read(HERE/'labels.json');count=supervision['source_frames']
    mask=prediction(cache,logits,count);known={}
    for name in ('weaken','keep','unknown'):
        intervals=[r for r in supervision['ranges'] if r['label']==name]
        n=sum(r['end']-r['start'] for r in intervals)
        hit=sum(int(mask[r['start']:r['end']].sum()) for r in intervals)
        known[name]={'seconds':n/48000,'predicted_seconds':hit/48000,'coverage':hit/n if n else None}
    annotations=[]
    for part,row in read(HERE/'review-snapshot.json')['saved'].items():
        for a in row['annotations']:
            annotations.append({'part':part,'id':a['id'],'label':a['label'],'prediction_fraction':float(mask[a['start']:a['end']].mean())})
    return {'known':known,'annotations':annotations,'commands':int((probabilities(logits)>=THRESHOLD).sum()),
            'explicit_keep_hit_ids':[a['id'] for a in annotations if a['label']=='keep' and a['prediction_fraction']>0]}


def verify():
    torch.set_num_threads(1)
    cache=Cache('meeting');head=model();logits=cache.evaluate(head)
    original=cache.rows[:,9:].reshape(-1,3,2)
    delta=float(np.max(np.abs(logits-original)))
    assert delta<1e-3,delta
    assert np.array_equal(probabilities(logits)>=THRESHOLD,probabilities(original)>=THRESHOLD)
    baseline=read(ROOT/'build/reports/meeting-model-rerun-build15-v1/cadence20/comparison.json')
    count=read(HERE/'labels.json')['source_frames'];expected=np.zeros(count,bool)
    for row in baseline['new_intervals']:expected[round(row['start_sec']*48000):round(row['end_sec']*48000)]=True
    np.testing.assert_array_equal(prediction(cache,logits,count),expected)
    labels=cache.labels(np.load(HERE/'cells20ms.npz')['action'])
    assert (labels==1).any() and (labels==0).any()
    save('native-prefix-verification.json',{'passed':True,'queries':len(cache.calls),'rows':len(cache.rows),'feature_bytes':len(cache.features)*4,
        'torch_onnx_logits_max_abs':delta,'native_baseline_commands_identical':True,'native_baseline_union_exact':True,
        'model_sha256':sha(ORIGINAL),'sources':{str(p.relative_to(ROOT)):sha(p) for p in [cache.path/'queries.csv',cache.path/'features.f32',cache.path/'analysis16.f32',HERE/'capture-build.json',HERE/'cells20ms.npz',HERE/'experiment.py']},
        'supervised_call_count':int((labels!=-100).any(axis=1).sum()),'positive_call_count':int((labels==1).any(axis=1).sum()),
        'negative_call_count':int((labels==0).any(axis=1).sum()),'max_input_positions':cache.width,'uses_future_audio':False})
    save('native-baseline.json',meeting_score(cache,logits))
    print('Native prefix features reproduce original commands; max Torch/ONNX logit error',delta,flush=True)


if __name__=='__main__':verify()
