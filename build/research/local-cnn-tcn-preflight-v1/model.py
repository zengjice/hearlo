"""Original local CNN and an untrained causal task head; no task quality claim."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RATE=16000
HISTORY=32000
CADENCE=640


def prepare_prefix(raw,end):
    if end<640 or end%320 or end>len(raw):raise ValueError('Need an arrived complete native source block')
    start=max(0,end-HISTORY)
    values=np.zeros(HISTORY,np.float32)
    values[HISTORY-(end-start):]=raw[start:end].astype(np.float32)/np.float32(32768)
    return values


def cells(end):
    if end<640 or end%320:raise ValueError('Invalid native source endpoint')
    result=[]
    for index in [97,98]:
        center=end-HISTORY+200+index*320
        if center<0:continue
        result.append({'vector_index':index,'center':center,'cell_start':0 if center==200 else center-160,'cell_end':center+160})
    return result


class CausalBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.dilation=dilation
        self.norms=nn.ModuleList([nn.LayerNorm(64),nn.LayerNorm(64)])
        self.convs=nn.ModuleList([nn.Conv1d(64,64,3,dilation=dilation),nn.Conv1d(64,64,3,dilation=dilation)])

    def forward(self,x):
        residual=x
        for norm,conv in zip(self.norms,self.convs):
            x=F.gelu(norm(x.transpose(1,2)).transpose(1,2))
            x=conv(F.pad(x,(2*self.dilation,0)))
        return x+residual


class TemporalHead(nn.Module):
    def __init__(self):
        super().__init__();self.input_norm=nn.LayerNorm(512);self.project=nn.Linear(512,64)
        self.blocks=nn.ModuleList([CausalBlock(d) for d in [1,2,4]])
        self.action=nn.Linear(64,2);self.pool=nn.Linear(64,3)

    def forward(self,features):
        x=F.gelu(self.project(self.input_norm(features.transpose(1,2)))).transpose(1,2)
        for block in self.blocks:x=block(x)
        x=x.transpose(1,2)
        return {'action':self.action(x),'pool':self.pool(x)}


class Detector(nn.Module):
    def __init__(self,frontend,head):
        super().__init__();self.frontend=frontend;self.head=head

    def forward(self,values):
        features=self.frontend(values)
        return features,self.head(features)
