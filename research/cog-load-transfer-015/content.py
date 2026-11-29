"""Delta update with tied content addresses, an optional tied value path, and learned write control."""
import torch
from torch import nn
from torch.nn import functional as F
from model import delta
class ContentCOG(nn.Module):
    def __init__(self,parent,width,seed,tied=True):
        super().__init__();self.native=parent;self.width=width;self.tied=tied;self.disabled=False
        torch.manual_seed(seed+27015)
        self.address=nn.Linear(3*128,width,bias=False)
        self.value=nn.Linear(128,48,bias=False);nn.init.orthogonal_(self.value.weight)
        self.restore=None if tied else nn.Linear(48,128,bias=False)
        self.context=nn.Conv1d(128,48,16)
        self.write=nn.Linear(48,1);nn.init.constant_(self.write.bias,-1.3)
        self.scale=nn.Parameter(torch.tensor(1.0))
        self.write_lag=nn.Parameter(torch.zeros(5));self.read_lag=nn.Parameter(torch.zeros(5))
    def forward(self,x,state=None,carry=False):
        z,native_state,_=self.native(x,state=None if state is None else state[0],features=True)
        hist=x.new_zeros(len(x),15) if state is None else state[1]
        seq=torch.cat([hist,x],1);emb=self.native.parent.core.emb;e=emb(seq)
        t=x.size(1);short=e[:,-(t+6):]
        a=F.normalize(self.address(torch.cat([short[:,:-2],short[:,1:-1],short[:,2:]],-1)),dim=-1)
        lags=torch.stack([a[:,4-i:4-i+t] for i in range(5)],2)
        k=F.normalize((lags*self.write_lag.softmax(0)[None,None,:,None]).sum(2),dim=-1)
        q=F.normalize((lags*self.read_lag.softmax(0)[None,None,:,None]).sum(2),dim=-1)
        gate=self.write(self.context(e.transpose(1,2)).transpose(1,2).tanh()).sigmoid().squeeze(-1)
        matrix=e.new_zeros(len(x),self.width,48) if state is None else state[2]
        out,new=delta(k,self.value(e[:,-t:]),q,gate,matrix)
        residual=out@self.value.weight if self.tied else self.restore(out)
        if not self.disabled:
            branch=self.scale*F.linear(residual,emb.weight)
            if getattr(self,"capture",False):self.branch_logits=branch
            z=(self.native_gain*z if hasattr(self,"native_gain") else z)+branch
        return (z,(native_state,seq[:,-15:],new)) if carry else z
