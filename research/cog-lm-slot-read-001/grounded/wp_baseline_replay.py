"""Read-only CPU replay of the two original GPU checkpoints; does not train."""
import argparse, json, statistics
from pathlib import Path
import torch
import foundation as f
import whole_passages as w
import whole_passages_data as d
import tri_parent as tri

def run(a):
    torch.set_num_threads(3)
    src=a.parent
    assert d.sha(src)==w.PINS[a.arm]
    p=json.loads(Path('whole-passages-panel-private.json').read_bytes())
    assert len(p)==64 and d.h(d.jd(p))=='7f595cc3ca81b977adb9a7775aa2ba7ba3447ccabb98d9a4241a5a5c782fd2b8'
    ck=torch.load(src,weights_only=True,map_location='cpu')
    assert ck['arm']==a.arm and ck['step']==2400
    m=tri.build('17m',('H' if a.arm=='cog' else 'A')*12,9301)
    m.load_state_dict(ck['model'],strict=True);del ck
    rows,s=w.measure(m,p,'cpu')
    result=dict(arm=a.arm,checkpoint_sha256=w.PINS[a.arm],n=len(rows),rows=rows,summary=s,panel_sha256=d.h(d.jd(p)),device='cpu',training_steps=0)
    a.out.write_text(json.dumps(result))
    print('WP_BASELINE',a.arm,s,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=w.ARMS,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
