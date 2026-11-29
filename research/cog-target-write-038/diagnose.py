from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cog-copy-fidelity-037'))
import scale037 as old
from scale037 import torch,np,json,data,F,S,ProcessPoolExecutor,model
def save(name,obj):(P/name).write_text(json.dumps(obj,separators=(',',':')))
ARMS=['native','omit','gain','align','gain_align','omit_gain_align','away','donor_payload','donor_key','donor_gain','bank0','bank1','banks','r0','r1','both_r','banks_r1','query0','query1','query_both','read0','read1','read_both','norm_only','direction_only','other_read','full']
@torch.inference_mode()
def run(job):
    seed,number=job;torch.set_num_threads(1);m,_=model(seed,24,8);m.eval();x,y,q=data.build(384,number)
    env=type(m.parent.core.blocks[0]).forward.__globals__;native=env['delta'];out={a:[] for a in ARMS};stats=[]
    for off in range(0,len(x),16):
        full=torch.from_numpy(x[off:off+16]).repeat_interleave(4,0);ix=torch.arange(len(full));owner=ix%4;at=torch.from_numpy(q[off:off+16]).flatten()-8;atw=2*owner+1;target=full[ix,atw];iso=full[:,:8].clone();iso[(torch.arange(8)//2)[None,:]!=owner[:,None]]=0
        cache=[];states=[]
        for head in (full[:,:8],iso):
            snaps=[]
            def trace(k,v,q,g,b):
                msg,end=native(k,v,q,g,b);snaps.append((k,v,q,g,b,msg,end));return msg,end
            try:
                env['delta']=trace;_,st=m.features(head);states.append(st);m.features(full[:,8:],st)
            finally:env['delta']=native
            cache.append(snaps)
        vals=[]
        for n in (0,1):
            k,v,q0,g,b,_,end=cache[0][n];qr=cache[0][n+2][2][ix,at];rr=cache[0][n+2][5][ix,at];dr=cache[1][n+2][5][ix,at]
            vals.extend([g[ix,atw],(end*qr[:,:,None]).sum(1).norm(dim=1),rr.norm(dim=1),dr.norm(dim=1),F.cosine_similarity(rr,dr), (k[ix,atw]*qr).sum(1)])
        stats.extend(torch.stack(vals,1).tolist())
        for arm in ARMS:
            layers=[];st,don=states
            for n,((r,b),(rr,bb)) in enumerate(zip(st[0],don[0])):
                k,v,_,g,mem,_,_=cache[0][n];dk,dv,_,dg,*_=cache[1][n];qq=cache[0][n+2][2][ix,at]
                for i in range(8):
                    targetpos=(atw==i);ki=k[:,i];vi=v[:,i];gi=g[:,i]
                    if arm in ('omit','omit_gain_align') and i%2:gi=gi.masked_fill(~targetpos,0.)
                    if arm in ('gain','gain_align','omit_gain_align'):gi=torch.where(targetpos,1.,gi)
                    if arm in ('align','gain_align','omit_gain_align','away','donor_key'):
                        key=dk[:,i] if arm=='donor_key' else (-qq if arm=='away' else qq)
                        ki=torch.where(targetpos[:,None],key,ki)
                    if arm=='donor_payload':vi=torch.where(targetpos[:,None],dv[:,i],vi)
                    if arm=='donor_gain':gi=torch.where(targetpos,dg[:,i],gi)
                    residual=vi-(ki[:,None]@mem).squeeze(1);mem=mem+ki[:,:,None]*(gi[:,None]*residual)[:,None,:]
                if arm in ('banks',f'bank{n}','banks_r1','full'):mem=bb[:,8:]
                if arm in ('both_r',f'r{n}','full') or (arm=='banks_r1' and n==1):r=rr
                layers.append((r,torch.cat((b[:,:8] if arm!='full' else bb[:,:8],mem),1)))
            call=[0]
            def read(k,v,q,g,b):
                n=call[0];call[0]+=1
                if arm in (f'query{n}','query_both'):
                    q=q.clone();q[ix,at]=cache[1][n+2][2][ix,at]
                msg,end=native(k,v,q,g,b)
                if arm in (f'read{n}','read_both','norm_only','direction_only','other_read'):
                    cur=msg[ix,at];d=cache[1][n+2][5][ix,at]
                    if arm=='norm_only':d=F.normalize(cur,dim=-1)*d.norm(dim=-1,keepdim=True)
                    if arm=='direction_only':d=F.normalize(d,dim=-1)*cur.norm(dim=-1,keepdim=True)
                    if arm=='other_read':d=d.roll(4,0)
                    msg=msg.clone();msg[ix,at]=d
                return msg,end
            try:
                env['delta']=read;h,_=m.features(full[:,8:],(layers,st[1] if arm!='full' else don[1]));z=F.linear(h[ix,at],m.parent.core.emb.weight);pred=z.argmax(1)
            finally:env['delta']=native
            out[arm].extend(torch.stack((target,pred,(~(pred[:,None]==full[:,1:8:2]).any(1)).long()),1).tolist())
    if number==379111:
        prev=json.loads((old.P/f'writes-{seed}.json').read_text())
        for a,b in [('native','native'),('omit','omit_other_value')]:assert out[a]==prev[b]
    save(f'diag-{number}-{seed}.json',dict(pred=out,energy=stats))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for number in (379111,388101):list(ex.map(run,[(seed,number) for seed in S]))
