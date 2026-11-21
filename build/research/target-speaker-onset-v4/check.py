"""Checks on the causal schedule and on the two optional entry decisions."""
import numpy as np
from experiment import trace
from prefix import boundaries

def sample(blocks=55):
    scores=np.full((blocks,2,1),np.nan)
    scores[::2,0,0]=.61
    scores[::4,1,0]=.40
    return dict(solo=np.full((blocks,4),.91),overlap=np.zeros((blocks,4)),change=np.zeros((blocks,4),bool),
                scores=scores,costs=np.ones((blocks,3)),crop=np.full(blocks,-1,int))

def wet(f,policy):
    return trace(f,0,policy)[0].reshape(-1,4)

f=sample()
assert not wet(f,'base').any()
assert not wet(f,'early')[:2].any() and wet(f,'early')[2:].all()
f['scores'][6:,0,0]=.39
assert not wet(f,'early')[6:].any()  # early output alone cannot seed normal sustain
f=sample()
f['change'][10,0]=True
m=wet(f,'early')
assert m[9].all() and not m[10:30].any() and m[32].all()
f=sample()
f['crop'][10:16:2]=320
assert not wet(f,'prefix')[:12].any()
assert wet(f,'prefix')[12:16].all() and not wet(f,'prefix')[16:].any()
f['change'][13,1]=True
assert not wet(f,'prefix')[13,1:].any()
f=sample()
f['costs'][2,1]=30
assert not wet(f,'early')[2].any() and wet(f,'early')[3].all()
f=sample()
f['solo'][1:7]=.2
assert list(boundaries(f))[7]==280
for policy in ('base','early','prefix'):
    f=sample()
    f['crop'][::2]=320
    before=wet(f,policy)[:17]
    f['change'][17:]=True
    f['scores'][17:]=.1
    assert np.array_equal(before,wet(f,policy)[:17])
print('Separate clocks, fresh distinct evidence, switch and quiet resets, no inherited early lock, prefix invariance OK')
