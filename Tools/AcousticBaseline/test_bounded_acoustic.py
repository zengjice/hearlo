import unittest
import numpy as np
import torch

from bounded_acoustic import availability, batch, infer, sampling_plan, valid_starts
from causal_context_fusion import CausalContextFusion
from model import FillerTCN


def row(count=400):
    return {'source': {'split': 'train'}, 'acoustics': np.repeat(np.arange(count,dtype=np.float32)[:,None],40,axis=1),
            'labels': np.zeros(count,np.int64), 'actions': np.zeros(count,np.int64)}


class FrameModel(torch.nn.Module):
    def forward(self,x,context):
        values=x[:,0:1,-context.shape[-1]:]
        return torch.cat((torch.zeros_like(values),values),dim=1)


class BoundedAcousticTests(unittest.TestCase):
    def test_batch_shifts_source_without_shifting_targets(self):
        source=row(); source['actions']=np.arange(400,dtype=np.int64)
        for right in [0,4]:
            x,c,y=batch([source],np.array([[0,100]]),32,right,'cpu')
            np.testing.assert_array_equal(x[0,0].numpy(),np.arange(38+right,132+right))
            np.testing.assert_array_equal(y[0].numpy(),np.arange(100,132))
            self.assertEqual(c.shape,(1,642,32));self.assertEqual(int(c.count_nonzero()),0)
        with self.assertRaises(ValueError):batch([source],np.array([[0,370]]),32,4,'cpu')

    def test_available_time_charges_future_and_unobserved_tail(self):
        source,observed,ready=availability(10,4,5)
        np.testing.assert_array_equal(source,np.arange(4,14))
        np.testing.assert_array_equal(observed,np.arange(10)<6)
        np.testing.assert_allclose(ready[:6],np.arange(5,11)/100+.005,rtol=0,atol=1e-15)
        self.assertTrue(np.isinf(ready[6:]).all())

    def test_eof_does_not_predict_from_padded_future(self):
        source=row(10)
        p,_=infer(FrameModel(),source,4,'cpu',block=3)
        expected=torch.softmax(torch.tensor([[0.,float(i)] for i in range(4,10)]),1).numpy()
        np.testing.assert_allclose(p[:6],expected,rtol=0,atol=1e-7)
        np.testing.assert_array_equal(p[6:],np.tile([1.,0.],(4,1)))

    def test_sampling_is_deterministic_and_reserves_maximum_lookahead(self):
        a,b=row(),row(500);a['actions'][200:230]=-100
        config={'seed':24,'epochs':2,'steps':3,'batch':4,'chunk':32}
        first=sampling_plan([a,b],config,4)
        np.testing.assert_array_equal(first,sampling_plan([a,b],config,4))
        for i,start in first.reshape(-1,2):
            chosen=[a,b][i]
            self.assertGreaterEqual(start,62);self.assertLessEqual(start+32+4,len(chosen['labels']))
            self.assertGreaterEqual(int((chosen['actions'][start:start+32]>=0).sum()),16)
        b['source']['split']='development'
        with self.assertRaises(ValueError):sampling_plan([b],config,4)
        a['actions'][:]=-100
        with self.assertRaises(ValueError):valid_starts(a,32,4)

    def test_real_causal_network_has_bounded_future_and_block_equivalence(self):
        torch.set_num_threads(2);torch.manual_seed(17)
        state=FillerTCN(np.zeros(40,np.float32),np.ones(40,np.float32),width=4).state_dict()
        model=CausalContextFusion(state,False).eval()
        source=row(407);source['acoustics']=np.random.default_rng(18).normal(size=(407,40)).astype(np.float32)
        for right in [0,4]:
            full,_=infer(model,source,right,'cpu',block=407)
            chunked,_=infer(model,source,right,'cpu',block=37)
            np.testing.assert_allclose(full,chunked,rtol=2e-5,atol=2e-6)
            altered={**source,'acoustics':source['acoustics'].copy()}
            altered['acoustics'][200+right:]*=-100
            after,_=infer(model,altered,right,'cpu',block=407)
            np.testing.assert_array_equal(full[:200],after[:200])
            prefix={k:(v[:250] if isinstance(v,np.ndarray) else v) for k,v in source.items()}
            before,_=infer(model,prefix,right,'cpu',block=37)
            np.testing.assert_allclose(before[:250-right],full[:250-right],rtol=2e-5,atol=2e-6)


if __name__=='__main__':unittest.main()
