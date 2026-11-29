"""Two-by-two single-byte substitutions in the revision word, holding the passage fixed."""
from independent import *
@torch.inference_mode()
def trace(job):
    seed,arm=job
    m=restore(seed,'owner','ctx-{}-owner-2')
    if arm!='parent':m.load_state_dict(torch.load(HERE/f'{seed}-{arm}.pt',weights_only=True))
    ws,ns=new_panel()
    out={}
    for word in ('File','Tile','Fale','Tale','Proof','Fable','Truth','Story','Valid','Bogus','Evidence','Hearsay'):
        rows=[examples(w,roster,(word,word))[0] for w,roster in zip(ws,ns)]
        margins=[]
        for j in range(0,len(rows),24):
            z,y=s.old.forward(m,rows[j:j+24])
            old=[48+int(w[1][w[2]]) for w in ws[j:j+24]]
            idx=torch.arange(len(old))
            margins.extend((z[idx,y]-z[idx,old]).tolist())
        out[word]=margins
    (HERE/f'margin-{seed}-{arm}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    scores=json.loads((HERE/'selection.json').read_text())
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(trace,[(seed,arm) for arm in dict.fromkeys(('parent','0-0-0',max(scores,key=scores.get))) for seed in SEEDS]))
