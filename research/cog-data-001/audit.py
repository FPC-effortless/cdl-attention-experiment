"""Independently audit a materialized corpus; output only aggregate metadata."""
import argparse, collections, json, pathlib, sqlite3, tempfile
from build import canonical, digest, norm, keys, filehash

def require(ok, message):
    if not ok: raise ValueError(message)

def audit(root):
    from tokenizers import Tokenizer
    manifest=json.loads((root/'manifest.json').read_text())
    cfg=json.loads((root/'recipe.json').read_text())
    pins=json.loads((root/'revisions.json').read_text())
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    require(manifest['status']=='materialized_pending_audit','build incomplete')
    require(manifest['revisions']==pins,'revision mismatch')
    for name,h in manifest['files'].items():
        require(filehash(root/name)==h,'file hash mismatch: '+name)
    reserved=set(json.loads((root/'reserved_hashes.json').read_text()))
    specs={s['id']:s for s in cfg['sources']}
    counts=collections.defaultdict(collections.Counter)
    checked=0
    text_counts=collections.defaultdict(collections.Counter)
    with tempfile.TemporaryDirectory() as td:
        db=sqlite3.connect(pathlib.Path(td)/'audit.sqlite')
        db.execute('CREATE TABLE ids (h TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE groups (h TEXT PRIMARY KEY, split TEXT NOT NULL)')
        for stage in dict.fromkeys(s['stage'] for s in cfg['sources']):
            for split in ('train','validation','test'):
                with (root/f'{stage}.{split}.jsonl').open(encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line); p=r['payload']; s=specs[r['source']]
                        require(s['stage']==stage and s['kind']==r['kind'] and s['repo']==r['repo'] and pins[r['repo']]==r['revision'],'source identity mismatch')
                        h=digest(norm(p['text'])) if 'text' in p else digest(canonical(p))
                        require(h==r['id'],'record hash mismatch')
                        db.execute('INSERT INTO ids VALUES (?)',(h,))
                        group=keys(p)
                        require(group and not any(k in reserved for k in group),'reserved prompt or empty group')
                        for k in group:
                            prev=db.execute('SELECT split FROM groups WHERE h=?',(k,)).fetchone()
                            require(prev is None or prev[0]==split,'group crosses splits')
                            db.execute('INSERT OR IGNORE INTO groups VALUES (?,?)',(k,split))
                        c=counts[s['id']]; c[split+'_rows']+=1
                        n=r['token_count_inventory']
                        require(type(n)==int and n>0 and n>=s.get('min_tokens',0),'invalid token count')
                        if split=='train': c['train_tokens']+=n
                        if s['kind']=='text':
                            # Counts use original UTF-8, not normalized hashes or JSON serialization.
                            t=text_counts[(stage,split,s['id'])]
                            t['documents']+=1
                            t['utf8_bytes']+=len(p['text'].encode('utf-8'))
                            t['bpe_content_tokens']+=n-1
                            t['document_end_tokens']+=1
                        # Full counting uses the saved inventory; independently retokenize a deterministic subset.
                        if int(h[:8],16)%101==0 or c[split+'_rows']==1:
                            from build import text_for_count
                            require(len(tok.encode(text_for_count(p),add_special_tokens=False).ids)+1==n,'token count mismatch')
                            checked+=1
                db.commit()
        db.close()
    for sid,s in specs.items():
        c=counts[sid]; expected=manifest['sources'][sid]
        for k in ('train_rows','train_tokens','validation_rows','test_rows'):
            require(c[k]==expected[k],'source count mismatch: '+sid+' '+k)
        unit='train_tokens' if 'tokens' in s else 'train_rows'
        require(c[unit]>=s.get('tokens',s.get('rows')),'quota not met: '+sid)
    profiles=[]
    totals=collections.defaultdict(collections.Counter)
    def summarize(t):
        result=dict(t)
        result['bytes_per_bpe_content_token']=t['utf8_bytes']/t['bpe_content_tokens'] if t['bpe_content_tokens'] else None
        return result
    for (stage,split,sid),t in sorted(text_counts.items()):
        profiles.append({'stage':stage,'split':split,'source':sid,**summarize(t)})
        totals[(stage,split)].update(t)
    calibration={'basis':'UTF-8 original text / saved BPE content-token inventory (excluding EOS); subset independently retokenized','per_source':profiles,'per_stage_split':[{'stage':stage,'split':split,**summarize(t)} for (stage,split),t in sorted(totals.items())],'limitations':['corpus inventory, not actual training presentations or packed targets','exact-deduplicated documents, not globally unique byte substrings','native byte model special tokens and context packing must be measured separately']}
    return {'status':'exact_integrity_pass_pending_contamination_audit','sources':{k:dict(v) for k,v in counts.items()},'total_rows':sum(v[k] for v in counts.values() for k in ('train_rows','validation_rows','test_rows')),'retokenized_rows':checked,'vocab_size':tok.get_vocab_size(),'tokenization_calibration':calibration,'limitations':['not a privacy, near-duplicate, or benchmark substring contamination audit','inventory counts are not packed training loss tokens','source rights still apply','RL rewards unverified']}

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('corpus',type=pathlib.Path); parser.add_argument('--report',type=pathlib.Path,required=True)
    a=parser.parse_args(); r=audit(a.corpus); a.report.write_text(json.dumps(r,indent=2)+'\n'); print(json.dumps({'status':r['status'],'total_rows':r['total_rows'],'retokenized_rows':r['retokenized_rows'],'vocab_size':r['vocab_size']}))
