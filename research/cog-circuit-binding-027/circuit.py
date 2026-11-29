from contextual import CogLayer,D,hard,scan,delta,F,torch
class CircuitLayer(CogLayer):
    def forward(self,h,ax,payload_map,state=None,side=None):
        typ,key,val=ax
        a=hard(key.softmax(-1));role=hard(typ.softmax(-1))
        w=role[...,1:2]+role[...,3:4];rd=role[...,2:3];gate=w*a
        u=self.norm(h);z,g=self.inp(u).chunk(2,-1)
        g=.5+.49*g.sigmoid()
        g=g.unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],D//2,2).flatten(-2)
        r,rs=scan(z.tanh(),g,None if state is None else state[0])
        bank=h.new_zeros(h.size(0),(56 if self.sparse else 32),8) if state is None else state[1]
        slot,bg=bank[:,:8],bank[:,8:]
        payload=payload_map(val.softmax(-1)).tanh()
        v=payload*role[...,1:2]
        zz=v.unsqueeze(-2).expand(-1,-1,8,-1);aa=(1-gate).unsqueeze(-1).expand_as(zz)
        if self.training:
            seq,ns=scan(zz.flatten(-2),aa.flatten(-2),slot.flatten(-2))
            seq=seq.unflatten(-1,(8,8));ns=ns.unflatten(-1,(8,8))
        else:
            _,t=h.shape[:2]
            idx=((torch.arange(t,device=h.device)[None,:,None]+1)*gate.long()).cummax(1).values
            seq=torch.cat((slot[:,None],zz),1).gather(1,idx[...,None].expand(-1,-1,-1,8))
            ns=seq[:,-1].clone()
        write_input=u+self.alpha*r if self.alpha else u
        k=F.normalize(self.address(write_input)[...,8:],dim=-1)
        q=F.normalize(self.readaddr(u)[...,8:],dim=-1)
        if self.sparse:
            k=self.sparsify(k)
            q=self.sparsify(q)
        encoded=F.normalize(self.encoder(u),dim=-1)
        context=u+r
        load=self.load_key(context).sigmoid()
        if self.hold:
            discrete=(load>.5).to(load.dtype)
            load=load+(discrete-load).detach()
        register,final_register=scan(encoded,(1-load).expand_as(encoded),None if state is None else state[2])
        before=torch.cat(((torch.zeros_like(register[:,:1]) if state is None else state[2][:,None]),register[:,:-1]),1)
        if self.compare:
            signal=(F.normalize(before,dim=-1)*encoded).sum(-1,keepdim=True)
        else:
            signal=self.linear_match(torch.cat((before,encoded),-1)).tanh()
        sample=self.sample_match(context).sigmoid()
        match,final_match=scan(signal,1-sample,None if state is None else state[3])
        gain=(self.write(write_input)+self.strength*match).squeeze(-1).sigmoid().square()*role[...,0]
        mb,nb=delta(k,self.payload(write_input).tanh(),q,gain,bg)
        msg=(a.unsqueeze(-1)*seq).sum(-2)*(rd+w)+mb*role[...,0:1]
        out=r+self.combine(u+r).sigmoid()*self.direct(msg)
        if side is not None:out=out+side
        h=h+self.out(out);h=h+self.ff(self.norm2(h))
        return h,(rs,torch.cat((ns,nb),1),final_register,final_match)

    def sparsify(self,x):
        expanded=x@self.expansion
        indices=expanded.abs().topk(6,dim=-1).indices
        selected=torch.zeros_like(expanded).scatter_(-1,indices,1.)
        return F.normalize(expanded*selected,dim=-1)
