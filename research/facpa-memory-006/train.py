"""Full 17M COG/FACPA memory-focused campaign. No miniature fallback."""
import argparse, base64, hashlib, json, math, os, random, time, types, zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PINS={
'campaign.py':'3638483835a4ed3f15bcc3d2194f333c653c72e8812302cea0700a29412bcccc',
'original-facpa-003a.py':'44960f3e0a818d6502df01bb7cae642fb75855f3a6615a21257a459991de8bd1',
'tournament/original/attention.py':'44960f3e0a818d6502df01bb7cae642fb75855f3a6615a21257a459991de8bd1',
'tournament/facpa_mixer.py':'5314e1f37824457692e870717de4dd720953583609586fb213aaf8f4c7117dd5',
'pinned/research/cog-transformer-001/model.py':'daad72e1f1969e5f306117b72db15d9e2a9d8d0eec758f6f59b3e8335e360c49',
'pinned/research/cog-structure-001/structure.py':'86c668d62ce1aec114650f12b1db6819f9f497c85bc9c34cd7023992465f1106',
'pinned/research/cog-structure-002/runtime.py':'65a659058ab74a33dc27f54b0b46149365cf1bbf9949cb0c4dc6ae90f544db3d',
'pinned/research/cog-lm-context-002-paired/tri_parent.py':'954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24'}
def sha(b):return hashlib.sha256(b).hexdigest()
def unpack():
    entries=json.loads((ROOT/'source-pinned.json').read_text())
    assert set(entries)==set(PINS)
    for name,e in entries.items():
        b=base64.b64decode(e['compressed_b64'])
        b=zlib.decompress(b,-15) if e['method']==8 else b
        assert len(b)==e['uncompressed'] and sha(b)==PINS[name],name
        p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
unpack()
import torch
import torch.nn.functional as F
from torch import nn
from campaign import build,pin,LearnedFACPA
from datasets import load_dataset
from huggingface_hub import HfApi
SEQ=2048
TARGET=25_000_000
ARMS=['native-lm','full-lm','facpa-lm','native-focus','full-focus','facpa-focus','tiered-focus']
LAYERS=(3,7,11)
WIKI='b08601e04326c79dfdd32d625aee71d232d685c3'
def model_for(arm,seed):
    if arm.startswith('native'):
        m=pin.build('native',seed=seed,target=17_000_000,d=384,depth=12,heads=6,kv_heads=2)
        with torch.no_grad():
            for k,n in m.named_modules():
                if isinstance(n,(nn.Linear,nn.Embedding)):
                    g=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'{seed}/{k}'.encode()).digest()[:8],'little'))
                    n.weight.normal_(0,.02 if isinstance(n,nn.Embedding) else 1/math.sqrt(n.in_features),generator=g)
                    if isinstance(n,nn.Linear) and n.bias is not None:n.bias.zero_()
                if isinstance(n,pin.P.Native):
                    nn.init.eye_(n.payload_map.weight);n.payload_map.bias.zero_()
    else:m,_=build('C1' if arm.startswith('full') else 'C2',seed)
    assert m.cfg.d==384 and m.cfg.depth==12 and abs(pin.count(m)-17_000_000)<=34000
    if arm=='tiered-focus':
        for i in LAYERS:
            def commit(self,memory,alpha,targets):
                rates=alpha.new_tensor([1.,.25,.0625,.015625]).repeat(4)
                return LearnedFACPA._prefix_commit(memory,alpha*rates,targets)
            m.blocks[i].op._prefix_commit=types.MethodType(commit,m.blocks[i].op)
    return m
def tensor(b,device):return torch.tensor(list(b),dtype=torch.long,device=device)[None]
def dump(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(p)
def qa_examples(ds):
    rows=[]
    for item in ds:
        a=item['answers']['text'][0] if item['answers']['text'] else ''
        if not a:continue
        context=item['context'].encode();answer=a.encode();q=('\nQuestion: '+item['question']+'\nAnswer: ').encode()
        start=context.find(answer)
        if start<0 or len(answer)>96 or len(context)+len(q)+len(answer)>SEQ or len(context)-start-len(answer)<128:continue
        rows.append((context,q,answer,item['id']))
    assert len(rows)>100
    return rows
def wiki_bytes(split):
    ds=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1',revision=WIKI,split=split)
    return '\n'.join(ds['text']).encode()
def qa_record(row,wiki,rng,n=SEQ):
    c,q,a,_=row
    # Real SQuAD passages, real WikiText distractor prefix; no supplied address.
    pad=n+1-len(c)-len(q)-len(a)
    assert pad>=0
    j=rng.randrange(0,len(wiki)-pad)
    b=wiki[j:j+pad]+c+q+a
    return b,len(b)-len(a),pad+len(c)
def erase(state):
    blocks,last=state
    return (tuple(dict(s,memory=torch.zeros_like(s['memory'])) if isinstance(s,dict) and 'memory' in s else s for s in blocks),last)
def trace(m,b,arm,device):
    traces={};hooks=[]
    if 'facpa' in arm or 'tiered' in arm:
        for i in LAYERS:
            def make(k):
                def hook(op,args):
                    h=args[0];a,r=op._route_sequence(h);eta=op.write_gate(h).float().sigmoid()
                    alpha=a*eta
                    if arm=='tiered-focus':alpha=alpha*alpha.new_tensor([1.,.25,.0625,.015625]).repeat(4)
                    traces[str(k)]={'read':r[0].float().cpu().tolist(),'write':alpha[0].float().cpu().tolist(),'survival':(1-alpha[0]).cumprod(0).float().cpu().tolist()}
                return hook
            hooks.append(m.blocks[i].op.register_forward_pre_hook(make(i)))
    _,s=m(tensor(b,device),carry=True)
    for h in hooks:h.remove()
    return traces,pin.state_bytes(s)
@torch.no_grad()
def evaluate(m,arm,device,wiki,qa,seed,limit=16):
    m.eval();rng=random.Random(9001);nll=correct=count=0
    for _ in range(8):
        j=rng.randrange(len(wiki)-SEQ-1);x=tensor(wiki[j:j+SEQ+1],device)
        z=m(x[:,:-1]);y=x[:,1:];nll+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));correct+=int((z.argmax(-1)==y).sum());count+=y.numel()
    qa_nll=ab_nll=qa_hits=ab_hits=qa_n=0;per=[]
    for row in qa[:limit]:
        b,ans,cut=qa_record(row,wiki,rng);x=tensor(b,device)
        _,state=m(x[:,:cut],carry=True)
        tail=x[:,cut:-1];y=x[:,ans:];z=m(tail,state)[:,-y.size(1):]
        za=m(tail,erase(state))[:,-y.size(1):]
        l=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));la=float(F.cross_entropy(za.flatten(0,1),y.flatten(),reduction='sum'))
        qa_nll+=l;ab_nll+=la;qa_hits+=int((z.argmax(-1)==y).sum());ab_hits+=int((za.argmax(-1)==y).sum());qa_n+=y.numel()
        per.append(dict(id=row[3],answer_bytes=y.numel(),answer_nll=l,erased_nll=la,exact_teacher_forced=bool((z.argmax(-1)==y).all()),erased_exact_teacher_forced=bool((za.argmax(-1)==y).all())))
    b,_,_=qa_record(qa[0],wiki,rng);traces,state_bytes=trace(m,b[:-1],arm,device)
    m.train()
    return dict(bpb=nll/count/math.log(2),accuracy=correct/count,validation_bytes=count,answer_bpb=qa_nll/qa_n/math.log(2),answer_accuracy=qa_hits/qa_n,bank_ablation_bpb=(ab_nll-qa_nll)/qa_n/math.log(2),erased_answer_accuracy=ab_hits/qa_n,qa_examples=len(per),qa_answer_bytes=qa_n,per_question=per,state_bytes=state_bytes,slot_trace=traces)
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--squad-revision',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=17400);p.add_argument('--resume',type=Path);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    assert a.device!='cuda' or torch.cuda.is_available()
    torch.set_num_threads(min(4,os.cpu_count() or 1));torch.manual_seed(a.seed)
    device=torch.device(a.device);a.out.mkdir(parents=True,exist_ok=True)
    train=wiki_bytes('train');val=wiki_bytes('validation')
    sq=load_dataset('rajpurkar/squad',revision=a.squad_revision);qa=qa_examples(sq['train']);qv=qa_examples(sq['validation'])
    m=model_for(a.arm,a.seed).to(device);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.1)
    rng=random.Random(a.seed+1000);consumed=step=0;active=0.;start=time.monotonic()
    identity=dict(arm=a.arm,seed=a.seed,width=384,depth=12,context=SEQ,target=TARGET,parameters=pin.count(m),device=a.device,wiki_revision=WIKI,squad_revision=a.squad_revision,wiki_train_sha256=sha(train),wiki_validation_sha256=sha(val),qa_train_ids_sha256=sha(json.dumps([q[3] for q in qa]).encode()),qa_validation_ids_sha256=sha(json.dumps([q[3] for q in qv]).encode()),source_pins=PINS)
    if a.resume:
        c=torch.load(a.resume,map_location=device,weights_only=False);assert c['identity']==identity
        m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);rng.setstate(c['rng']);torch.set_rng_state(c['torch_rng']);consumed,step,active=c['consumed'],c['step'],c['active']
    dump(a.out/'identity.json',identity)
    def checkpoint(reason):
        tmp=a.out/'checkpoint.tmp';torch.save(dict(identity=identity,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),consumed=consumed,step=step,active=active),tmp);tmp.replace(a.out/'checkpoint.pt')
        dump(a.out/'status.json',dict(status='complete' if consumed==TARGET else 'partial',reason=reason,targets=consumed,steps=step,active_seconds=active))
    def log(row):
        with (a.out/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    focused=a.arm.endswith('focus');m.train()
    while consumed<TARGET and time.monotonic()-start<a.seconds:
        n=min(SEQ,TARGET-consumed);isqa=(step%3==2 and n==SEQ);t=time.monotonic()
        if isqa:
            row=qa[rng.randrange(len(qa))];b,ans,cut=qa_record(row,train,rng)
        else:
            j=rng.randrange(len(train)-n-1);b=train[j:j+n+1];ans=cut=None
        x=tensor(b,device);opt.zero_grad(set_to_none=True);z=m(x[:,:-1]);y=x[:,1:]
        ls=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none');loss=ls.mean()
        # Same examples and order in all arms. Focused arms emphasize true answer
        # bytes outside the local attention window; no oracle supplied at inference.
        if focused and isqa:loss=.4*loss+.6*ls[ans-1:].mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        active+=time.monotonic()-t;old=consumed;consumed+=n;step+=1
        if step==1 or step%25==0:log(dict(step=step,targets=consumed,loss=float(loss.detach()),active_seconds=active))
        if step==1 or step%100==0:checkpoint('periodic')
        if step==1 or any(old<k<=consumed for k in (1_000_000,5_000_000,10_000_000,25_000_000)):
            checkpoint('milestone');ev=evaluate(m,a.arm,device,val,qv,a.seed)
            dump(a.out/f'eval-{consumed}.json',ev)
            log(dict(event='evaluation',targets=consumed,**{k:v for k,v in ev.items() if k not in ('slot_trace','per_question')}))
    checkpoint('target reached' if consumed==TARGET else 'runner segment deadline')
    if consumed>0:
        ev=evaluate(m,a.arm,device,val,qv,a.seed);dump(a.out/f'final-{consumed}.json',ev)
    log(dict(event='end',targets=consumed,complete=consumed==TARGET))
if __name__=='__main__':main()
