"""Streaming multihead delta memory with learned byte-trigram addresses and lag selection."""
import torch
from torch import nn
from torch.nn import functional as F
from model import delta
class LagBank(nn.Module):
    def __init__(self,native,width,seed):
        super().__init__();self.native=native;self.width=width;self.disabled=False
        for p in native.parameters():p.requires_grad_(False)
        torch.manual_seed(seed+12015)
        self.addr=nn.ModuleList([nn.Linear(128,width,bias=False) for _ in range(3)])
        self.value=nn.Linear(128,32,bias=False);nn.init.orthogonal_(self.value.weight)
        self.conv=nn.Conv1d(128,48,22)
        self.write=nn.Linear(48,5);nn.init.constant_(self.write.bias,-.6)
        self.query_mix=nn.Parameter(torch.zeros(5,5))
        self.heads=nn.Parameter(torch.zeros(5))
        self.gain=nn.Parameter(torch.tensor(2.))
        self.blend=nn.Linear(48,1)
    def memory(self,x,hist=None,matrix=None):
        keep=33 if hasattr(self,"lex_table") else 21
        h=x.new_zeros(len(x),keep) if hist is None else hist
        seq=torch.cat((h,x),1);emb=self.token_table if hasattr(self,"token_table") else self.native.parent.core.emb
        e=emb(seq);t=x.size(1);u=e[:,-t-6:]
        feats=[a(u[:,j:j+t+4]).tanh() for j,a in enumerate(self.addr)]
        addr=F.normalize(feats[0]*feats[1]*feats[2],dim=-1)
        k=torch.stack([addr[:,4-j:4-j+t] for j in range(5)],1)
        q=F.normalize(torch.einsum("ij,bjtd->bitd",self.query_mix.softmax(-1),k),dim=-1)
        gate_inputs=e[:,-(t+21):]
        if hasattr(self,"shape_table"):
            symbols=seq[:,-(t+21):]
            shape=torch.zeros_like(symbols)
            shape=torch.where((symbols>=65)&(symbols<=90),1,shape)
            shape=torch.where((symbols>=97)&(symbols<=122),2,shape)
            shape=torch.where((symbols>=48)&(symbols<=57),3,shape)
            gate_inputs=self.shape_table(shape)
        raw=self.conv(gate_inputs.transpose(1,2))
        if hasattr(self,"lex_table"):
            ids=torch.zeros_like(seq[:,-(t+21):])
            # Last up to 12 consecutive ASCII letters, at every position.
            for j in range(12):
                offset=0 if getattr(self,"complete_only",False) else 1
                chars=seq[:,offset+j:offset+j+t+21]
                chars=torch.where((chars>=65)&(chars<=90),chars+32,chars)
                ids=torch.where((chars>=97)&(chars<=122),(ids*31+chars)%32749,0)
            mask=ids!=0
            if getattr(self,"complete_only",False):
                rawchars=seq[:,-(t+21):]
                mask=mask&~(((rawchars>=65)&(rawchars<=90))|((rawchars>=97)&(rawchars<=122)))
            features=self.lex_table(ids)*mask.unsqueeze(-1)
            raw=raw+self.lex_context(features.transpose(1,2))
        ctx=raw.transpose(1,2).tanh()
        g=self.write(ctx).sigmoid().transpose(1,2)
        v=self.value(e[:,-t:])[:,None].expand(-1,5,-1,-1)
        if matrix is None:matrix=e.new_zeros(len(x)*5,self.width,32)
        y,mat=delta(k.flatten(0,1),v.flatten(0,1),q.flatten(0,1),g.flatten(0,1),matrix)
        y=torch.einsum("i,bitd->btd",self.heads.softmax(0),y.reshape(len(x),5,t,32))
        z=F.linear((y@self.value.weight)*self.gain,emb.weight)
        return z,self.blend(ctx).sigmoid(),seq[:,-keep:],mat
    def forward(self,x,state=None,carry=False):
        with torch.no_grad():z,st=self.native(x,state=None if state is None else state[0],carry=True)
        b,g,h,new=self.memory(x,None if state is None else state[1],None if state is None else state[2])
        if not self.disabled:z=(1-g)*z+g*b
        return (z,(st,h,new)) if carry else z
