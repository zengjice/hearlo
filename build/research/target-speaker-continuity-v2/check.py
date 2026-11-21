import numpy as np
from replay import route


def synthetic(blocks=64):
    scores=np.full((blocks,2,1),np.nan)
    scores[::4,1,0]=.6
    return dict(solo=np.full((blocks,4),.8), overlap=np.zeros((blocks,4)),
                change=np.zeros((blocks,4),bool), costs=np.ones((blocks,3)),scores=scores)


def wet(f):
    return route(f,0,'continuity')[0].reshape(-1,4)


f=synthetic()
assert wet(f).all()
f['scores'][::4,1,0]=.4
assert not wet(f).any()
f['scores'][0,1,0]=.6
assert wet(f).all()
f['scores'][8,1,0]=.2
assert not wet(f)[8:].any()
f=synthetic()
f['change'][10,1]=True
result=wet(f)
assert result[10,0] and not result[10,1:].any()
assert not result[11:28].any() and result[36].all()
f=synthetic()
f['overlap'][10,2]=.51
assert not wet(f)[10,2:].any()
f=synthetic()
f['costs'][0,2]=30
mask=wet(f)
assert not mask[0].any() and mask[1].all()
f=synthetic()
f['scores'][4:,1,0]=np.nan
mask=wet(f)
assert mask[6].all() and not mask[7:].any()
f=synthetic()
before=wet(f)[:16]
f['change'][16:]=True
f['scores'][16:,1,0]=.1
assert np.array_equal(before,wet(f)[:16])
print('Entry, continuation, low confidence, turn-switch, overlap, deadline, age and prefix invariance OK')

f=synthetic()
f['scores'][::2,0,0]=.6
def selected(data):
    return route(data,0,'short_veto')[0].reshape(-1,4)

mask=selected(f)
assert not mask[:8].any() and mask[8:].all()
f['scores'][4,1,0]=.49
mask=selected(f)
assert not mask[:16].any() and mask[16:].all()
f['scores'][24,0,0]=.25
mask=selected(f)
assert mask[23].all() and not mask[24:26].any() and mask[26].all()
f['scores'][32:,0,0]=np.nan
mask=selected(f)
assert mask[34].all() and not mask[35:].any()
f=synthetic()
f['scores'][::2,0,0]=.6
before=selected(f)[:25]
f['scores'][26:,:,0]=.1
f['change'][25:]=True
assert np.array_equal(selected(f)[:25],before)
print('Three fresh anchors, short veto and expiry, and causal playback verified')
