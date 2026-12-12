"""Matched supervised HotpotQA passage binding + answer generation.
Train on real complete passages; no gold support in the prompt. Verified private storage required for quality fits; explicit CPU or CUDA.
"""
import argparse,hashlib,json,os,random,re,string,tempfile,uuid
from pathlib import Path
import torch
from torch.nn import functional as F
from model import build,Model,Config,MODES,count,state_bytes
from train import atomic_save
from preserve_checkpoint import package,private_upload,sha
from hotpot_residency import classify

def load_rows(path):
    with open(path) as f:return [json.loads(line) for line in f]

def sources():
    here=Path(__file__).resolve().parent
    return {str(p.relative_to(here.parent)):sha(p) for p in [Path(__file__).resolve(),here/"model.py",here/"train.py",here/"prepare_hotpot.py",here/"hotpot_residency.py",here.parent/"cog-structure-002/runtime.py",here.parent/"cog-structure-001/structure.py",here.parent/"cog-lm-context-002-paired/tri_parent.py"]}

def verify_storage():
    from huggingface_hub import HfApi,hf_hub_download
    token=os.environ.get("HF_TOKEN");repo=os.environ.get("HF_PRIVATE_REPO")
    if not token or not repo:raise RuntimeError("private checkpoint storage required; refusing quality training")
    api=HfApi(token=token)
    if api.repo_info(repo,repo_type="model").private is not True:raise RuntimeError("private model repo required")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"probe.txt";p.write_text(uuid.uuid4().hex)
        name="storage-probes/hotpot-"+uuid.uuid4().hex+".txt"
        c=api.upload_file(path_or_fileobj=str(p),path_in_repo=name,repo_id=repo,repo_type="model")
        d=hf_hub_download(repo,name,repo_type="model",revision=c.oid,token=token,local_dir=str(Path(tmp)/"remote"),force_download=True)
        if sha(d)!=sha(p):raise RuntimeError("private write/read probe failed")

def tensor(raw,device):return torch.tensor(list(raw),dtype=torch.long,device=device)[None]

def objective(model,case,device,lm_weight):
    prompt=case["prompt"].encode();target=case["target"].encode()
    z=tensor(prompt+target,device)
    logits=model(z[:,:-1])
    qa=F.cross_entropy(logits[:,len(prompt)-1:].flatten(0,1),z[:,len(prompt):].flatten())
    lm=F.cross_entropy(logits[:,:len(prompt)-1].flatten(0,1),z[:,1:len(prompt)].flatten()) if lm_weight else qa.new_zeros(())
    return qa+lm_weight*lm,len(prompt)+len(target)-1,len(target),qa.detach(),lm.detach()

def training(a):
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA required but unavailable")
    if a.smoke:
        if a.examples!=2 or a.epochs!=1 or a.stop_step not in (0,1,2) or a.private_artifact_stage:raise ValueError("smoke permits only two real examples, including a bounded resume check")
    elif a.private_artifact_stage:
        if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REPOSITORY")!="FPC-effortless/woyengi-research-evidence" or os.environ.get("COG_PRIVATE_ARTIFACT_VERIFIED")!="true":raise RuntimeError("private artifact stage requires verified private workflow")
        if not a.stop_step or not a.pilot_train:raise ValueError("staged training requires frozen pilot and stop step")
    else:verify_storage()
    root=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=a.resume)
    train_path=root/"train.jsonl";dev_path=root/"validation.jsonl"
    if a.pilot_manifest or a.pilot_train:
        if not (a.pilot_manifest and a.pilot_train) or a.examples or a.smoke:raise ValueError("pilot manifest and train must be supplied together; no additional sampling")
        pm=json.loads(Path(a.pilot_manifest).read_text())
        if pm["splits"]["train"]["source_sha256"]!=sha(train_path) or pm["splits"]["validation"]["source_sha256"]!=sha(dev_path) or pm["pilot"]["sha256"]!=sha(a.pilot_train):raise ValueError("pilot provenance mismatch")
        rows=load_rows(a.pilot_train)
        from collections import Counter
        if len(set(r["id"] for r in rows))!=2000 or Counter(classify(r)["fine_stratum"] for r in rows)!={"archive_only":550,"cross_boundary":425,"local_only":25,"out_of_horizon":1000}:raise ValueError("expected exact 2000-case balanced panel")
    else:rows=load_rows(train_path)
    if not rows:raise ValueError("empty train")
    if a.examples:rows=rows[:a.examples] if a.smoke else random.Random(610).sample(rows,min(a.examples,len(rows)))
    device=torch.device(a.device);torch.manual_seed(a.seed)
    if a.device=="cuda":torch.backends.cuda.matmul.allow_tf32=False
    if a.topk!=2 and a.mode not in ("hybrid_assisted","hybrid_assisted_hard","hybrid_fifo"):raise ValueError("nondefault top-k requires an archive mode")
    model=build(a.mode,seed=a.seed,topk=a.topk).to(device)
    if a.pretrained or a.pretrained_sha256:
        if not (a.pretrained and a.pretrained_sha256) or a.resume or a.smoke:raise ValueError("explicit pinned pretraining required, incompatible with resume/smoke")
        if sha(a.pretrained)!=a.pretrained_sha256:raise ValueError("pretrained checkpoint digest mismatch")
        init=torch.load(a.pretrained,map_location="cpu",weights_only=True);ic=init["config"]
        if ic.get("model_config")!=vars(model.cfg):raise ValueError("pretrained architecture mismatch")
        here=Path(__file__).resolve().parent
        required=[here/"model.py",here.parent/"cog-structure-002/runtime.py",here.parent/"cog-structure-001/structure.py",here.parent/"cog-lm-context-002-paired/tri_parent.py"]
        for f in required:
            if ic.get("source_sha256",{}).get(str(f.relative_to(here.parent)))!=sha(f):raise ValueError("pretrained model source mismatch: "+str(f))
        if ic.get("task") is not None:raise ValueError("expected language-pretrained checkpoint, not another task fit")
        model.load_state_dict(init["model"],strict=True)
        del init
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.1,foreach=False,fused=False)
    cfg={"task":"hotpot_support_documents_and_answer_v1","model_config":vars(model.cfg),"params":count(model),"seed":a.seed,"epochs":a.epochs,"examples":a.examples,"lr":a.lr,"device":a.device,"precision":a.precision,"hardware":torch.cuda.get_device_name(device) if a.device=="cuda" else "CPU","torch":str(torch.__version__),"source_sha256":sources(),"train_sha256":sha(train_path),"valid_sha256":sha(dev_path),"checkpoint_every":a.checkpoint_every,"lm_weight":a.lm_weight,"pilot_train_sha256":sha(a.pilot_train) if a.pilot_train else None,"pretrained_sha256":a.pretrained_sha256,"scope":"engineering smoke" if a.smoke else "supervised natural QA"}
    step=seen=target_seen=0;cp=out/"checkpoint.pt"
    if a.resume:
        saved=torch.load(cp,map_location="cpu",weights_only=True)
        if not a.pretrained:cfg["pretrained_sha256"]=saved["config"].get("pretrained_sha256")
        if saved["config"]!=cfg:raise ValueError("resume config/source/data mismatch")
        model.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"]);torch.set_rng_state(saved["torch_rng"])
        if a.device=="cuda":torch.cuda.set_rng_state_all(saved["cuda_rng"])
        step,seen,target_seen=saved["step"],saved["seen"],saved["target_seen"]
    else:(out/"config.json").write_text(json.dumps(cfg,indent=2))
    total=len(rows)*a.epochs
    stop=a.stop_step if a.stop_step else total
    if not step<=stop<=total:raise ValueError("invalid stop step")
    if step==stop:return
    if not 0<=step<=total:raise ValueError("invalid checkpoint step")
    for epoch in range(a.epochs):
        order=list(range(len(rows)));random.Random(a.seed+10000*epoch).shuffle(order)
        for j,i in enumerate(order):
            if epoch*len(rows)+j<step:continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.precision=="bf16"):
                loss,n,targets,qa_loss,lm_loss=objective(model,rows[i],device,a.lm_weight)
            if not torch.isfinite(loss):raise RuntimeError("nonfinite objective")
            loss.backward()
            if step==0:
                missing=[name for name,p in model.named_parameters() if p.grad is None]
                if missing:raise RuntimeError("disconnected gradients: "+str(missing))
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            step+=1;seen+=n;target_seen+=targets
            if step%a.checkpoint_every==0 or step==stop:
                row={"step":step,"input_target_bytes":seen,"supervised_target_bytes":target_seen,"loss_nats":float(loss.detach()),"qa_loss_nats":float(qa_loss),"context_lm_loss_nats":float(lm_loss),"total_steps":total}
                atomic_save({"model":model.state_dict(),"optimizer":opt.state_dict(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if a.device=="cuda" else None,"config":cfg,"step":step,"seen":seen,"target_seen":target_seen,"row":row},cp)
                if not a.smoke and not a.private_artifact_stage:
                    with tempfile.TemporaryDirectory(dir=out.parent) as td:
                        dest=Path(td)/"package"
                        with torch.random.fork_rng(devices=[]):receipt=package(cp,dest,include_resume=True)
                        remote=private_upload(dest,receipt)
                        (out/"private-upload-receipt.json").write_text(json.dumps(remote,indent=2))
                print(json.dumps(row),flush=True)
            if step==stop:return

def normalize(text):
    text="".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text).split())
def f1(pred,gold):
    from collections import Counter
    p,g=normalize(pred).split(),normalize(gold).split()
    if not p or not g:return float(p==g)
    if (set(p)&{"yes","no","noanswer"} or set(g)&{"yes","no","noanswer"}) and p!=g:return 0.
    overlap=sum((Counter(p)&Counter(g)).values())
    return 2*overlap/(len(p)+len(g))
@torch.no_grad()
def generate(model,case,device,limit):
    prompt=tensor(case["prompt"].encode(),device);out,s=model(prompt,carry=True);raw=[]
    memory=state_bytes(s)
    for _ in range(limit):
        token=int(out[:,-1].argmax(-1));raw.append(token)
        if raw.count(10)>=2:break
        out,s=model(torch.tensor([[token]],device=device),s,True)
    text=bytes(raw).decode("utf-8",errors="replace")
    m=re.fullmatch(r"([0-9]{2}(?:,[0-9]{2})*)\nAnswer: ([^\n]*)\n",text)
    if not m:return None,"",memory
    seq=[int(v) for v in m.group(1).split(",")]
    if len(seq)!=len(set(seq)) or any(v>=len(case["titles"]) for v in seq):return None,"",memory
    return set(seq),m.group(2),memory
def evaluation(a):
    saved=torch.load(a.checkpoint,map_location="cpu",weights_only=True);cfg=saved["config"]
    root=Path(a.data)
    if cfg["task"]!="hotpot_support_documents_and_answer_v1" or cfg["source_sha256"]!=sources() or cfg["valid_sha256"]!=sha(root/"validation.jsonl"):raise ValueError("checkpoint identity mismatch")
    device=torch.device(a.device);m=Model(Config(**cfg["model_config"])).to(device)
    m.load_state_dict(saved["model"]);m.eval()
    rows=load_rows(root/"validation.jsonl")
    if a.eval_shards<1 or not 0<=a.eval_shard<a.eval_shards:raise ValueError("invalid evaluation shard")
    rows=rows[a.eval_shard::a.eval_shards]
    if a.eval_limit:rows=rows[:a.eval_limit]
    scores=[]
    for case in rows:
        pred,answer,memory=generate(m,case,device,a.max_generation)
        gold=set(case["support"]);ev=float(pred==gold);af=f1(answer,case["answer"]);ae=float(normalize(answer)==normalize(case["answer"]))
        ef=2*len(pred&gold)/(len(pred)+len(gold)) if pred is not None else 0.
        scores.append({"id":case["id"],"type":case["type"],"residency_stratum":classify(case)["stratum"],"fine_stratum":classify(case)["fine_stratum"],"any_support_beyond_2624":any(len(case["prompt"].encode())-e>2624 for _,_,s,e in case["support_spans"]),"parse_ok":pred is not None,"evidence_em":ev,"evidence_f1":ef,"answer_em":ae,"answer_f1":af,"joint_em":ev*ae,"joint_f1":ef*af,"persistent_bytes":memory})
    summary={k:sum(r[k] for r in scores)/len(scores) for k in ("parse_ok","evidence_em","evidence_f1","answer_em","answer_f1","joint_em","joint_f1")}
    strata={}
    for label,items in (("bridge",[r for r in scores if r["type"]=="bridge"]),("comparison",[r for r in scores if r["type"]=="comparison"]),("beyond_2624",[r for r in scores if r["any_support_beyond_2624"]]),("within_2624",[r for r in scores if not r["any_support_beyond_2624"]]),("exact_in_horizon",[r for r in scores if r["residency_stratum"]=="in_horizon"]),("exact_out_of_horizon",[r for r in scores if r["residency_stratum"]=="out_of_horizon"]),("archive_only",[r for r in scores if r["fine_stratum"]=="archive_only"]),("cross_boundary",[r for r in scores if r["fine_stratum"]=="cross_boundary"]),("local_only",[r for r in scores if r["fine_stratum"]=="local_only"])):
        if items:strata[label]={"n":len(items),**{k:sum(r[k] for r in items)/len(items) for k in summary}}
    result={"scope":"engineering smoke only" if cfg["scope"]=="engineering smoke" else "filtered HotpotQA document-level evidence and free generation; not official sentence-level Hotpot score","mode":cfg["model_config"]["mode"],"topk":cfg["model_config"]["topk"],"seed":cfg["seed"],"step":saved["step"],"checkpoint_sha256":sha(a.checkpoint),"validation_sha256":cfg["valid_sha256"],"cases":len(scores),"eval_shard":a.eval_shard,"eval_shards":a.eval_shards,"summary":summary,"strata":strata,"rows":scores}
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cuda");p.add_argument("--mode",choices=MODES,default="native");p.add_argument("--seed",type=int,default=17);p.add_argument("--examples",type=int,default=0);p.add_argument("--epochs",type=int,default=1);p.add_argument("--lr",type=float,default=3e-4);p.add_argument("--precision",choices=["fp32","bf16"],default="fp32");p.add_argument("--checkpoint-every",type=int,default=250);p.add_argument("--resume",action="store_true");p.add_argument("--smoke",action="store_true");p.add_argument("--checkpoint");p.add_argument("--eval-limit",type=int,default=0);p.add_argument("--max-generation",type=int,default=160);p.add_argument("--pilot-manifest");p.add_argument("--pilot-train");p.add_argument("--pretrained");p.add_argument("--pretrained-sha256");p.add_argument("--topk",type=int,choices=[2,4,8,16],default=2);p.add_argument("--lm-weight",type=float,default=.1);p.add_argument("--stop-step",type=int,default=0);p.add_argument("--private-artifact-stage",action="store_true");p.add_argument("--eval-shards",type=int,default=1);p.add_argument("--eval-shard",type=int,default=0);a=p.parse_args()
    if not 0<=a.lm_weight<=1:raise ValueError("invalid LM weight")
    if min(a.epochs,a.checkpoint_every,a.max_generation)<1 or min(a.examples,a.eval_limit)<0:raise ValueError("invalid arguments")
    if a.checkpoint:evaluation(a)
    else:training(a)
