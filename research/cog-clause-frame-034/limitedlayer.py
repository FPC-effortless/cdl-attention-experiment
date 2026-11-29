from contextual import CogLayer,D,hard,scan,delta,F,torch
class LimitedGainLayer(CogLayer):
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
        prior_key=torch.zeros_like(encoded[:,:1]) if state is None else state[4][:,None]
        delayed=torch.cat((prior_key,encoded[:,:-1]),1)
        carry=()
        if getattr(self,'accumulate',False):
            # Each ASCII word starts at phase zero. Circular shifts preserve byte order.
            letter=self.letters
            n=letter.size(1)
            t=torch.arange(1,n+1,device=h.device)[None,:].expand_as(letter)
            reset=torch.where(letter,0,t).cummax(1).values
            length=t-reset
            if state is not None:length=length+(reset==0)*state[6][:,None]
            phase=(length-1).clamp_min(0)
            embedding=F.normalize(self.encoder(self.raw),dim=-1)
            dims=torch.arange(embedding.size(-1),device=h.device)
            shifted=embedding.gather(-1,(dims-phase[...,None])%len(dims))*letter[...,None]
            shifted=shifted*torch.where((phase==0)[...,None],self.prefix_weight,1.)
            sums=shifted.cumsum(1)
            zero=torch.zeros_like(sums[:,:1])
            word=sums-torch.cat((zero,sums),1).gather(1,reset[...,None].expand_as(sums))
            if state is not None:word=word+(reset==0)[...,None]*state[5][:,None]
            previous=zero if state is None else state[5][:,None]
            delayed=F.normalize(torch.cat((previous,word[:,:-1]),1),dim=-1)
            carry=(word[:,-1],length[:,-1])
        context=u+r
        load=self.load_key(context).sigmoid()
        if self.hold:
            discrete=(load>.5).to(load.dtype)
            load=load+(discrete-load).detach()
        load=load*self.edges
        attempts=load[...,0]>0.5
        reg=encoded.new_zeros(encoded.shape[0],encoded.shape[-1]) if state is None else state[2]
        allow_load=load.clone()
        # Recompute scores at the actual causal register, including changes earlier in this chunk.
        frame=self.frame
        veto=load.new_zeros(attempts.shape)
        for i in self.edges[...,0].any(0).nonzero().flatten().tolist():
            sim=F.cosine_similarity(reg,delayed[:,i],dim=-1)
            feat=torch.cat((frame[:,i],sim[:,None],reg.norm(dim=-1,keepdim=True),attempts[:,i,None].float()),1)
            score=self.policy(feat).sigmoid()
            deny=score[:,0]>self.threshold
            if self.collect:self.samples.append((i,feat.detach().clone()))
            allow_load[:,i,0]=torch.where(deny,0.,load[:,i,0])
            active=attempts[:,i] if self.coupled else self.edges[:,i,0]
            veto[:,i]=(active&(score[:,1]>self.threshold)).float()
            reg=torch.where((allow_load[:,i,0]>.5)[:,None],delayed[:,i],reg)
        register,final_register=scan(delayed,(1-allow_load).expand_as(encoded),None if state is None else state[2])
        before=torch.cat(((torch.zeros_like(register[:,:1]) if state is None else state[2][:,None]),register[:,:-1]),1)
        if self.compare:
            signal=(F.normalize(before,dim=-1)*delayed).sum(-1,keepdim=True)
        else:
            signal=self.linear_match(torch.cat((before,delayed),-1)).tanh()
        sample=self.sample_match(context).sigmoid()*self.edges*(1-veto[...,None])
        match,final_match=scan(signal,1-sample,None if state is None else state[3])
        adjustment=self.strength*match
        if getattr(self,'signed',False):
            reset=self.clause_end[...,None]
            retention=torch.where(reset,torch.zeros_like(sample),1-sample)
            baseline=self.conf_threshold.tanh()
            if self.adaptive:
                prior=h.new_zeros(len(h),1) if state is None else state[8]
                avg,last_avg=scan(signal,1-.25*self.edges.to(h.dtype),prior)
                previous=torch.cat((prior[:,None],avg[:,:-1]),1)
                baseline=(baseline+.10*previous).clamp(-.99,.995)
            signed_value=self.conf_scale.exp().clamp(max=64)*(signal-baseline)
            adjusted,final_adjusted=scan(torch.where(reset,0.,signed_value),retention,None if state is None else state[7])
            adjustment=adjusted
            carry=(*carry,final_adjusted)
            if self.adaptive:carry=(*carry,last_avg)
        gain_logit=(self.write(write_input)+adjustment).squeeze(-1)
        if getattr(self,'capture_gain',False):self.logit_trace=gain_logit
        gain=gain_logit.sigmoid().square()*role[...,0]
        # Latch the incoming last-word cosine at the first colon of each clause.
        first_colon=(frame[...,59]>0)&(frame[...,7]>0)
        prior=None if state is None else state[8]
        retain=(~(first_colon|self.clause_end))[...,None].to(h.dtype)
        header,final_header=scan(torch.where(first_colon[...,None],signal,0.),retain,prior)
        factors=torch.cat((frame[...,:11],frame[...,59:],header,adjustment,
                           self.write(write_input),gain[...,None],role[...,:1]),-1)
        if self.record_gain:self.data_gain=(factors.detach(),gain.detach())
        if self.correct_gain:
            pred=self.gain_head(factors).squeeze(-1).sigmoid()
            change=(pred-gain).clamp_min(0)
            permit=(gain<self.low)&(change>self.min_diff)
            gain=gain+change*role[...,0]*self.blend*permit
        carry=(*carry,final_header)
        mb,nb=delta(k,self.payload(write_input).tanh(),q,gain,bg)
        msg=(a.unsqueeze(-1)*seq).sum(-2)*(rd+w)+mb*role[...,0:1]
        out=r+self.combine(u+r).sigmoid()*self.direct(msg)
        if side is not None:out=out+side
        h=h+self.out(out);h=h+self.ff(self.norm2(h))
        return h,(rs,torch.cat((ns,nb),1),final_register,final_match,encoded[:,-1],*carry)

    def sparsify(self,x):
        expanded=x@self.expansion
        indices=expanded.abs().topk(6,dim=-1).indices
        selected=torch.zeros_like(expanded).scatter_(-1,indices,1.)
        return F.normalize(expanded*selected,dim=-1)
