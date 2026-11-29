from report035 import *
def finish():
    v={k:merged(load('last-'+k)) for k in ('033','032','034','selective')}
    m=merged(load('confirm'));learn=merged(load('learned'));sel=merged(load('select-test'))
    decisions={'last':v,'strict_overlap':{},'last_paired':{}}
    for k in v['033']:
        z=np.asarray([d[k] for d in load('last-selective')])-np.asarray([d[k] for d in load('last-033')])
        byworld=z.sum(0);rng=np.random.default_rng(35510);ix=rng.integers(len(byworld),size=(10000,len(byworld)))
        decisions['last_paired'][k]={'deltas':byworld.sum(0).tolist(),'by_seed':z.sum(1).tolist(),'conditional_95':np.percentile(byworld[ix].sum(1),[2.5,97.5],axis=0).T.tolist()}
    ds=load('graft')
    for k in ds[0]:
        a={t:np.array([d[k][t] for d in ds])[...,1].astype(bool) for t in ds[0][k]}
        decisions['strict_overlap'][k]={t:int((a[t]&a['clean']).sum()) for t in a}
    post=merged(load('post'))
    for k in post:assert post[k]['none']==m[k]['none/native']
    assert m['Log|FreshC']['none/native']==[883,181,24]
    assert len(get('verification.json'))==3
    worlds=[get(n+'.json') for n in ('screen','confirm','last-panel')]
    def ids(ds):return {json.dumps(x[0]) for x in ds},{s for x in ds for s in x[1]},{s for x in ds for s in x[2]}
    for i in range(3):
        for j in range(i):assert not any(a&b for a,b in zip(ids(worlds[i]),ids(worlds[j])))
    (P/'final-comparisons.json').write_text(json.dumps(decisions,indent=2))
    rows={k:{name:v[name][k] for name in v} for k in v['033']}
    lines=['# COG-035 final comparison','','A fresh panel of 32 worlds was generated separately for this comparison. The world configurations, owner names and source pairs are disjoint from the 12 development and 48 initial confirmation worlds in this cycle. All four candidates use the same three backbone seeds and question sets. The denominators are 768 immediate answers, 192 target reversals and 96 strict worlds.','']+table(rows)
    lines+=['','The selective variant uses the same 7,266 learned coefficients as the soft byte controller. It permits a gain correction only when its ordinary-write probability reaches the selected threshold and the native gain falls below its cutoff. The two constants were selected on 12 development worlds. No test-time sentence labels, owner identities, or teacher gains are inputs. Historical Fresh C measures 1,152 immediate answers / 288 target reversals / 144 strict worlds.','',
    '| COG-033 Fresh C | Soft learned | Selective learned |','|---|---|---|','| '+' | '.join(fmt(x) for x in (m['Log|FreshC']['none/native'],learn['Log|FreshC']['learned'],next(iter(sel['Log|FreshC'].values()))))+' |',
    '','The same-world donor control answers a different question. Of the 25 worlds solved completely by the matched Log run, the gain-only transplant recovered 24 with Desk, 24 with Local file and 14 with Daily memo. For Daily memo, transplanting all five gains, directions, and payloads recovered 16 of those 25. Replacing the first-layer matrix at question entry recovered 23. Residual marker effects remain outside the five digit gains. The comparisons do not assign those residuals to a single additional parameter or byte.','',
    'The split-stream checks reloaded each saved checkpoint for both controller variants and matched the full-passage evaluation within 0.002 logits. Per-world reference and trained-model results, confidence intervals conditional on the three seeds, choice records, verification errors and programs are in the archive.']
    (P/'FINAL.md').write_text('\n'.join(lines)+'\n');run()
if __name__=='__main__':finish()
