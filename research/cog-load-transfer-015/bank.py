"""A bounded learned delta bank with shared causal byte-window addresses."""
import sys,math
import torch
from torch import nn
from torch.nn import functional as F
from model import delta
class WindowBank(nn.Module):
    def __init__(self,native,width,seed):
        super().__init__();self.native=native;self.width=width
        torch.manual_seed(seed+815)
        self.address=nn.Linear(128*3,width,bias=False)
        self.value=nn.Linear(128,24)
        self.in_gate=nn.Linear(128,1);self.out_gate=nn.Linear(128,1)
        self.project=nn.Linear(24,128,bias=False)
        nn.init.normal_(self.project.weight,std=.006)
        self.write_lag=nn.Parameter(torch.zeros(5));self.read_lag=nn.Parameter(torch.zeros(5))
        self.disabled=False
    def forward(self,x,state=None,carry=False):
        native_state=None if state is None else state[0]
        logits,next_native,h=self.native(x,state=native_state,features=True)
        emb=self.native.parent.core.emb
        history=x.new_zeros(len(x),6) if state is None else state[1]
        seq=torch.cat([history,x],1);e=emb(seq);t=x.shape[1]
        addr=F.normalize(self.address(torch.cat((e[:,:-2],e[:,1:-1],e[:,2:]),-1)),dim=-1)
        lagged=torch.stack([addr[:,4-j:4-j+t] for j in range(5)],2)
        k=F.normalize((lagged*self.write_lag.softmax(0)[None,None,:,None]).sum(2),dim=-1)
        q=F.normalize((lagged*self.read_lag.softmax(0)[None,None,:,None]).sum(2),dim=-1)
        matrix=h.new_zeros(len(x),self.width,24) if state is None else state[2]
        value,new=delta(k,self.value(h).tanh(),q,self.in_gate(h).sigmoid().squeeze(-1),matrix)
        if not self.disabled:
            logits=logits+F.linear(self.project(value)*self.out_gate(h).sigmoid(),emb.weight)
        return (logits,(next_native,seq[:,-6:],new)) if carry else logits
