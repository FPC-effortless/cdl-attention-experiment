"""Cross-split leakage audit and pre-training pin. Reads only genuine input files."""
import collections,json,re,sys
from pathlib import Path
import whole_passages_data as d
import foundation_next as prior

def check(wiki,dwie,panel,output):
    assert d.sha(wiki)==d.WIKI_TRAIN and d.sha(dwie)=='76f072fd6bd533446fb5764bbadf8454964febbac26b1edfcfbbba6b06b64eb0'
    q=json.loads(panel.read_bytes())
    assert len(q)==64 and d.h(d.jd(q))=='7f595cc3ca81b977adb9a7775aa2ba7ba3447ccabb98d9a4241a5a5c782fd2b8'
    grams=collections.defaultdict(set)
    token=re.compile(rb'[a-z0-9]+')
    for p in q:
        # The context words and target together, excluding any synthetic boundary.
        for k in ('full',):
            words=token.findall((p['prompts'][k]+p['target']).encode().lower())
            for i in range(len(words)-12):grams[words[i]].add(tuple(words[i:i+13]))
    pool=d.docs(wiki);pool=[x for x in pool if len(x[1])>prior.f.L]
    draws0=prior.next_draw(pool);assert prior.hash_draw(draws0)=='e70942ac329ad1c3af85f3c5877a7100c32f6005a26321baf9f8f3e8acc8fea1'
    # Sample eligible train docs from both official training folds only.
    dw=d.docs(dwie); assert not ({r['id'] for r in q}&{k for k,_ in dw})
    overlaps=[]
    for k,raw in pool+dw:
        words=token.findall(raw.lower())
        if any(tuple(words[i:i+13]) in gg for i in range(len(words)-12) if (gg:=grams.get(words[i]))):
            overlaps.append(k)
    # Record automatically selected exclusions, before looking at outputs.
    excluded=set(overlaps)
    train=pool+dw
    blocked=set(draws0) | {(i,j) for i,j in prior.f.batches(pool)}
    draw,bank=d.make_draw([(k,b'' if k in excluded else b) for k,b in train],blocked)
    assert len(draw)==len(set(draw))==d.B*d.PLAN[-1] and not set(draw)&blocked
    assert all(len(train[i][1][j:j+d.L+1])==d.L+1 for i,j in draw)
    manifest=dict(protocol='COG-LM-WHOLE-PASSAGES-001',panel_sha256=d.h(d.jd(q)),ordered_ids_sha256=d.h(''.join(r['id'] for r in q).encode()),wiki_sha256=d.sha(wiki),dwie_sha256=d.sha(dwie),draw_sha256=prior.hash_draw(draw),excluded_ids=sorted(excluded),n=len(q),named_pool=bank,batches=d.PLAN[-1],batch=d.B,window=d.L,plan=list(d.PLAN),seed=d.SEED,acceptance='full >=8/64 AND full-minus-foil >=6/64 AND full-minus-local >=6/64; this is a development screen')
    output.write_bytes(d.jd(manifest))
    print(json.dumps(manifest))
if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
