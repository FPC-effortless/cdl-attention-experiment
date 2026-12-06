def time_cog_checkpoints_only():
    import hashlib,io,json,math,pathlib,pickletools,random,statistics,sys,time,urllib.request,torch
    root=pathlib.Path('cog_slot_rolling_001').resolve()
    cache=pathlib.Path('__marimo__/cache/cog_slot_rolling_001')
    assert torch.cuda.is_available()
    root.mkdir(exist_ok=True)
    src=root/'source'; src.mkdir(exist_ok=True)
    base='https://raw.githubusercontent.com/FPC-effortless/cdl-attention-experiment/'
    files={'tri_parent.py':('4220b57e751ea1d50d2a9e2bec2eedf76fd980b7/research/cog-lm-context-002-paired/','954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24'),'slot_read.py':('1d1c8d514bcce4185e01ee24804735c6abaeb6fb/research/cog-lm-slot-read-001/','3346886bcf457785f37f8d0ef508ec984c174b0c573ab79d770c5de84a534487')}
    for name,(ref,h) in files.items():
        p=src/name
        raw=p.read_bytes() if p.exists() else urllib.request.urlopen(base+ref+name,timeout=35).read()
        assert hashlib.sha256(raw).hexdigest()==h
        if not p.exists():p.write_bytes(raw)
    sys.path.insert(0,str(src))
    import tri_parent as tri
    from slot_read import add_slot_reader
    assert pathlib.Path(tri.__file__).resolve()==src/'tri_parent.py'
    torch.set_float32_matmul_precision('highest')
    models={}; states={}; hashes={}
    raw_prompt=('A government report described the vote and the subsequent public response. The report was published in the morning. ' * 10).encode()[:1024]
    prefix=torch.tensor([list(raw_prompt)],device='cuda');sym=torch.tensor([[32]],device='cuda')
    for arm in ('native','local','history'):
        model=tri.build('17m','H'*12,9301)
        if arm!='native': add_slot_reader(tri,model,source=arm)
        path=root/arm/'weights.pt'
        if path.exists():
            raw=path.read_bytes(); hashes[arm]=hashlib.sha256(raw).hexdigest()
            assert hashes[arm]==dict(native='cb56547b116ef3e0cb5500d7b2001716f55982d5c034d278ea8b37fc78a154ed',local='e41cd3b3a49a1fd677642ff081a0bc48db9d266afee576efbea5d0c9983d9534',history='7af52ebed166bef3dd8a5d9ff642107d4f87a2c42a14088aae5aedb2ff7059a1')[arm]
            obj=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            assert (obj['arm'],obj['steps'],obj['seed'])==(arm,320,9481)
        else:
            saved=list((cache/arm/'320'/'_capture').glob('*.pickle'));assert len(saved)==1,(arm,len(saved))
            previous=None; values=[]
            for op,arg,_ in pickletools.genops(saved[0].read_bytes()):
                if op.name in ('SHORT_BINUNICODE','BINUNICODE'):previous=arg
                if op.name in ('BINBYTES','BINBYTES8') and len(arg)>200000000:values.append((previous,arg))
            assert len(values)==1
            sha,raw=values[0]; assert hashlib.sha256(raw).hexdigest()==sha
            obj=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True); hashes[arm]=sha
            assert obj['step']==320 and obj['meta']['phase']==arm and obj['meta']['seed']==9481 and obj['meta']['draw']=='fec8d3af5f9cc6defbd057e17a1f788ea2b564a45b8228aefc01bcb04bed59b4'
        model.load_state_dict(obj['model'],strict=True);models[arm]=model.eval().cuda();del obj,raw
        print('COG_LATENCY_CHECKPOINT',arm,hashes[arm],flush=True)
    def compact(x): return tuple(compact(i) for i in x) if isinstance(x,tuple) else None if x is None else x.clone()
    with torch.inference_mode():
        for k,m in models.items():states[k]=compact(m(prefix,carry=True)[1])
        def call(k):
            st=states[k];m=models[k]
            torch.cuda.synchronize(); ts=time.perf_counter_ns()
            for _ in range(64): _,st=m(sym,state=st,carry=True)
            torch.cuda.synchronize(); return (time.perf_counter_ns()-ts)/64000000
        for k in models:
            for _ in range(3):call(k)
        logs={k:[] for k in models};rng=random.Random(9481)
        for _ in range(24):
            order=list(models);rng.shuffle(order)
            for k in order:logs[k].append(call(k))
    out=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),sha256=hashes,batch=1,prefill_bytes=len(raw_prompt),decode_bytes=64,rounds=24,ms_per_byte=logs,p50={k:statistics.median(v) for k,v in logs.items()},p95={k:sorted(v)[math.ceil(.95*len(v))-1] for k,v in logs.items()})
    print('COG_FACT_GPU_LATENCY '+json.dumps(out),flush=True)

time_cog_checkpoints_only()