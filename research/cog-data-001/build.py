"""Materialize a research-only, staged common corpus. No GPU required."""
import argparse, hashlib, json, pathlib, random, sqlite3, unicodedata, platform, importlib.metadata, traceback, sys
PHASE = {'phase': 'initialization'}

def mark(phase, **details):
    PHASE.clear(); PHASE.update(phase=phase, **details)

ROOT = pathlib.Path(__file__).resolve().parent

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def digest(x):
    return hashlib.sha256(x.encode('utf-8')).hexdigest()

def norm(x):
    return ' '.join(unicodedata.normalize('NFKC', x).casefold().split())

def messages(x):
    if not isinstance(x, list) or not x: raise ValueError('missing messages')
    for m in x:
        if not isinstance(m, dict) or m.get('role') not in ('system','user','assistant','tool') or not isinstance(m.get('content'), str):
            raise ValueError('unsupported message format')
    return x

def normalize(row, kind):
    if kind == 'text':
        t = row.get('text')
        if not isinstance(t, str) or len(t.strip()) < 40: raise ValueError('short or missing text')
        return {'text': t}
    if kind == 'mmlu':
        q, opts, ans = row['question'], row['choices'], int(row['answer'])
        if not isinstance(q,str) or not 0 <= ans < len(opts) <= 26: raise ValueError('bad choices')
        prompt=q+'\n'+'\n'.join(f'{chr(65+i)}. {o}' for i,o in enumerate(opts))
        return {'messages':[{'role':'user','content':prompt},{'role':'assistant','content':chr(65+ans)}], 'question':q}
    if kind == 'gsm8k':
        q,a=row['question'],row['answer']
        if not isinstance(q,str) or not isinstance(a,str): raise ValueError('bad QA')
        return {'messages':[{'role':'user','content':q},{'role':'assistant','content':a}], 'question':q}
    if kind == 'preference':
        c,r=messages(row['chosen']),messages(row['rejected'])
        if c[:-1] != r[:-1] or c[-1]['role'] != 'assistant' or r[-1]['role'] != 'assistant' or not c[:-1] or c[-1]==r[-1]: raise ValueError('invalid pair')
        return {'prompt':c[:-1],'chosen':c[-1:],'rejected':r[-1:]}
    m=messages(row.get('messages',row.get('conversations')))
    if kind=='chat':
        if m[-1]['role']!='assistant' or not any(a['role']=='user' for a in m): raise ValueError('invalid SFT conversation')
        if not m[-1]['content'].strip() and not m[-1].get('tool_calls'): raise ValueError('empty SFT target')
        return {'messages':m}
    if kind=='rollout':
        if m[-1]['role']=='assistant' and not m[-1]['content'].strip() and not m[-1].get('tool_calls'): m=m[:-1]
        if not m or m[-1]['role'] not in ('user','tool'): raise ValueError('not a rollout prompt')
        return {'prompt':m,'reward_metadata':{k:v for k,v in row.items() if k not in ('messages','conversations')},'reward_verified':False}
    raise ValueError(kind)

def keys(payload):
    if 'text' in payload: return [digest(norm(payload['text']))]
    m=payload.get('messages',payload.get('prompt',[]))
    k=[digest(norm(a['content'])) for a in m if a['role']=='user' and a['content'].strip()]
    if 'question' in payload: k.append(digest(norm(payload['question'])))
    return sorted(set(k))

def reserved_keys(row, kind):
    """Reserve evaluation prompts without requiring an SFT-ready answer.
    Fail closed on any row lacking a recoverable prompt.
    """
    if kind in ('mmlu', 'gsm8k'):
        q = row.get('question')
        if not isinstance(q, str) or not norm(q):
            raise ValueError('missing protected question')
        result = {digest(norm(q))}
        if kind == 'mmlu':
            opts = row.get('choices')
            if isinstance(opts, list) and opts and all(isinstance(o,str) for o in opts):
                formatted = q + '\n' + '\n'.join(f'{chr(65+i)}. {o}' for i,o in enumerate(opts))
                result.add(digest(norm(formatted)))
        return sorted(result)
    if kind == 'chat':
        m = row.get('messages', row.get('conversations'))
        if not isinstance(m, list) or not m:
            raise ValueError('missing protected conversation')
        prompts = []
        for a in m:
            if not isinstance(a, dict) or a.get('role') not in ('user','assistant','system','tool'):
                raise ValueError('unknown protected message schema')
            if a['role'] == 'user':
                t = a.get('content')
                if not isinstance(t, str) or not norm(t):
                    raise ValueError('unrecoverable protected user prompt')
                prompts.append(digest(norm(t)))
        if not prompts:
            raise ValueError('no protected user prompts')
        return sorted(set(prompts))
    raise ValueError('unsupported protected split kind')

def partition(payload):
    k=keys(payload)
    if not k: raise ValueError('no group key')
    b=int(k[0][:12],16)%1000
    return 'test' if b<5 else 'validation' if b<15 else 'train'

def text_for_count(p):
    if 'text' in p: return p['text']
    return canonical({k:v for k,v in p.items() if k not in ('question','reward_metadata','reward_verified')})

def stream(src, pins, seed, shuffle=True):
    from datasets import load_dataset
    rev=pins[src['repo']]
    if 'file' in src:
        url=f"https://huggingface.co/datasets/{src['repo']}/resolve/{rev}/{src['file']}"
        ds=load_dataset('json',data_files={'train':url},split='train',streaming=True)
    else:
        ds=load_dataset(src['repo'],src.get('config'),revision=rev,split=src.get('split','train'),streaming=True)
    if shuffle: ds=ds.shuffle(seed=seed,buffer_size=2048)
    yield from ds

def resolve(cfg):
    from huggingface_hub import HfApi
    api=HfApi()
    return {r:api.dataset_info(r).sha for r in sorted({s['repo'] for s in cfg['sources']+cfg['reserved']})}

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def filehash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def train_tokenizer(cfg,pins,reserved):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    def sample():
        for s in cfg['sources']:
            if s['stage']!='pretrain': continue
            mark('tokenizer_sample', source=s['id'])
            n=0
            for row in stream(s,pins,cfg['seed']):
                try: p=normalize(row,'text')
                except ValueError: continue
                if partition(p)!='train' or any(k in reserved for k in keys(p)): continue
                yield p['text'][:20000]; n+=1
                if n>=5000: break
    tok.train_from_iterator(sample(),trainers.BpeTrainer(vocab_size=cfg['vocab_size'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['<pad>','<bos>','<eos>','<unk>','<system>','<user>','<assistant>','<tool>']))
    return tok

def build(args):
    cfg=json.loads(args.config.read_text()); out=args.out
    if out.exists(): raise SystemExit('Output exists; use a new directory (never mix partial builds).')
    if not args.acknowledge_research_only: raise SystemExit('Review source rights first; mixed noncommercial terms. Pass --acknowledge-research-only only for authorized research.')
    out.mkdir(parents=True); write_json(out/'recipe.json',cfg)
    pins=json.loads(args.pins.read_text()) if args.pins else resolve(cfg)
    write_json(out/'revisions.json',pins)
    reserved=set()
    reserve_stats=[]
    for s in cfg['reserved']:
        mark('reserved_prompts', source=s['repo'], split=s['split'], rows_seen=0)
        before=len(reserved)
        for row in stream(s,pins,cfg['seed'],False):
            PHASE['rows_seen']+=1
            reserved.update(reserved_keys(row,s['kind']))
        if PHASE['rows_seen']==0: raise ValueError('empty protected split')
        reserve_stats.append({'source':s['repo'],'split':s['split'],'rows_seen':PHASE['rows_seen'],'new_unique_hashes':len(reserved)-before})
        write_json(out/'reservation_receipt.json',reserve_stats)
    write_json(out/'reserved_hashes.json',sorted(reserved))
    mark('tokenizer_train')
    tok=train_tokenizer(cfg,pins,reserved); tok.save(str(out/'tokenizer.json'))
    mark('initialize_dedup')
    db=sqlite3.connect(out/'dedup.sqlite'); db.execute('CREATE TABLE seen (h TEXT PRIMARY KEY)'); db.execute('CREATE TABLE groups (h TEXT PRIMARY KEY, split TEXT NOT NULL)')
    stats={}; files={}; rng=random.Random(cfg['seed'])
    def rows(s):
        st=stats[s['id']]={'train_rows':0,'train_tokens':0,'validation_rows':0,'test_rows':0,'invalid':0,'duplicate':0,'reserved':0,'split_conflict':0,'short':0,'oversize':0,'heldout_cap':0}
        unit='train_tokens' if 'tokens' in s else 'train_rows'; target=s.get('tokens',s.get('rows'))
        for row in stream(s,pins,cfg['seed']):
            try: p=normalize(row,s['kind']); group=keys(p); split=partition(p)
            except (KeyError,ValueError,TypeError,IndexError): st['invalid']+=1; continue
            if any(k in reserved for k in group): st['reserved']+=1; continue
            raw=text_for_count(p)
            if len(raw)>1000000: st['oversize']+=1; continue
            h=digest(norm(p['text'])) if 'text' in p else digest(canonical(p))
            if db.execute('SELECT 1 FROM seen WHERE h=?',(h,)).fetchone(): st['duplicate']+=1; continue
            prev={r[0] for k in group for r in db.execute('SELECT split FROM groups WHERE h=?',(k,))}
            if len(prev)>1 or (prev and split not in prev): st['split_conflict']+=1; continue
            n=len(tok.encode(raw,add_special_tokens=False).ids)+1
            if n<s.get('min_tokens',0): st['short']+=1; continue
            if split!='train' and st[split+'_rows']>=10000: st['heldout_cap']+=1; continue
            db.execute('INSERT INTO seen VALUES (?)',(h,)); db.executemany('INSERT OR IGNORE INTO groups VALUES (?,?)',((k,split) for k in group))
            st[split+'_rows']+=1
            if split=='train': st['train_tokens']+=n
            yield split,{'id':h,'source':s['id'],'repo':s['repo'],'revision':pins[s['repo']],'upstream_split':s.get('split','train'),'kind':s['kind'],'token_count_inventory':n,'payload':p}
            if st[unit]>=target: break
        st['target']=target; st['unit']=unit; st['target_met']=st[unit]>=target
    try:
        for stage in dict.fromkeys(s['stage'] for s in cfg['sources']):
            ss=[s for s in cfg['sources'] if s['stage']==stage]
            active=[(s,iter(rows(s))) for s in ss]
            for split in ('train','validation','test'):
                files[split]=(out/f'{stage}.{split}.jsonl').open('w',encoding='utf-8')
            while active:
                weights=[s.get('tokens',s.get('rows')) for s,_ in active]
                i=rng.choices(range(len(active)),weights=weights,k=1)[0]
                mark('materialize', stage=stage, source=active[i][0]['id'])
                try: split,record=next(active[i][1])
                except StopIteration: active.pop(i); continue
                files[split].write(canonical(record)+'\n')
            for f in files.values(): f.close()
            files.clear(); db.commit(); write_json(out/'progress.json',stats)
    finally:
        for f in files.values(): f.close()
        db.close()
    mark('finalize')
    complete=all(s['target_met'] for s in stats.values()) and len(stats)==len(cfg['sources'])
    manifest={'status':'materialized_pending_audit' if complete else 'incomplete_targets','sources':stats,'revisions':pins,'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ('datasets','tokenizers','huggingface_hub')},'files':{p.name:filehash(p) for p in sorted(out.iterdir()) if p.is_file()},'limitations':['exact/group hash checks only; web/near-duplicate contamination and PII audits pending','inventory token counts for structured rows are not assistant-loss token counts','RL records are prompts with unverified reward metadata, not executable rewards','whole text documents retained; token quota may overshoot by one record per source','not a commercial license clearance or a training-ready scientific freeze']}
    write_json(out/'manifest.json',manifest)
    if not complete: raise SystemExit('Some source quotas could not be met; see manifest.json. Do not train as a matched complete corpus.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=pathlib.Path,default=ROOT/'sources.json'); p.add_argument('--out',type=pathlib.Path,required=True); p.add_argument('--pins',type=pathlib.Path); p.add_argument('--acknowledge-research-only',action='store_true'); args=p.parse_args()
    try: build(args)
    except (Exception, SystemExit) as exc:
        # Never include exception text, locals, URLs or raw input in a public receipt.
        frames=[{'module':pathlib.Path(x.filename).name,'function':x.name,'line':x.lineno} for x in traceback.extract_tb(exc.__traceback__)]
        receipt={'status':'build_failed','exception_type':type(exc).__name__,'phase':dict(PHASE),'frames':frames}
        if isinstance(exc,OSError): receipt['errno']=exc.errno
        if args.out.is_dir(): write_json(args.out/'failure.json',receipt)
        print(json.dumps(receipt),file=sys.stderr)
        sys.exit(1)
