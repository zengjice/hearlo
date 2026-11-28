"""Focused checks for deadlines, causality, handoffs and overlap bypass."""
import numpy as np
from compare import choose, ready_probability


def features(blocks=24):
    return dict(solo=np.full((blocks,4),.95),overlap=np.zeros((blocks,4)),
                change=np.zeros((blocks,4),bool),costs=np.full((blocks,3),5.))


def mask(scores, cost, f):
    return choose(np.array(scores),np.array(cost),f)[0].reshape(-1,4)


assert np.array_equal(ready_probability([160,320,480],[200,5,4]),[360,365,484])
f=features()
m=mask([.90]*6,[12]*6,f)
assert not m[:2].any() and m[2:].all()
late=mask([.90]*6,[95]*6,f)
assert not late[:4].any() and late[4].all()
f['change'][7,1]=True
m=mask([.90]*6,[12]*6,f)
assert m[7,0] and not m[7,1:].any()
assert not m[8:10].any() and m[10].all()
f['overlap'][17,2:]=.70
m=mask([.90]*6,[12]*6,f)
assert m[17,:2].all() and not m[17,2:].any()
assert not m[18:22].any() and m[22:].all()
different_future=mask([.90,.90,.90,.90,0,0],[12]*6,f)
assert np.array_equal(m[:18],different_future[:18])
f['costs'][21,0]=34
assert not mask([.90]*6,[12]*6,f)[21].any()
print('Measured queue and audio cutoffs, handoff reset, overlap bypass, and causal replay passed')
