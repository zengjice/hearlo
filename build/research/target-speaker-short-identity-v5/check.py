import numpy as np
from trial import thresholds,accuracy,duration_bin,early_mask,boundaries

def case(other,target):
    return dict(targets=['x'],turns=[dict(who='y',scores=[[v] for v in other]),
                                     dict(who='x',scores=[[v] for v in target])])

gold=[case([.12,.23,.34],[.51,.49,.48]),case([.22,.18,.12],[.3,.3,.3])]
t=thresholds(gold)
assert np.allclose(t,[.23,.24,.35])
assert [x['fp'] for x in accuracy(gold,t)]==[0,0,0]
assert [duration_bin(x) for x in [400,499,500,600,699,700,800]]==[0,0,1,1,1,2,2]

n=58
scores=np.full((n,2,1),np.nan)
scores[::2,0,0]=.31
scores[::4,1,0]=.6
f=dict(solo=np.full((n,4),.85),overlap=np.zeros((n,4)),change=np.zeros((n,4),bool),
       scores=scores,costs=np.ones((n,3)))
def masks():return early_mask(f,0,np.array(list(boundaries(f))),[.3]*3).reshape(-1,4)
m=masks()
assert not m[:10].any() and m[10].all() and not m[26:].any()
f['change'][11,2]=True
m=masks()
assert m[11,:2].all() and not m[11,2:].any() and not m[12:21].any()
saved=m[:24].copy()
f['change'][24:]=True
f['scores'][24:]=.1
assert np.array_equal(saved,masks()[:24])
f['change'][:]=False
f['overlap'][10]=.7
assert not masks()[10].any()
f['overlap'][:]=0
f['scores'][10:24:2,0,0]=.29
assert not masks()[10:17].any()
f['scores'][10:24:2,0,0]=.31
f['costs'][10,1]=60
assert not masks()[10].any()
print('Duration bins, development negatives, two timely matches, boundary, overlap, expiry, prefix invariance OK')
