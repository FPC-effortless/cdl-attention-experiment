"""Render exact held-out totals from the retained case-level outputs."""
from report025 import *
def table(by):
    return ' | '.join(str(sum(r[k][m] for r in by.values())) for k,m in [
        ('near_known','reversals'),('near_novel','reversals'),('far_novel','reversals'),('near_known','strict'),('near_novel','strict')])
def main():
    out=results()
    text=['# COG 025 results','','The 96 primary test worlds are scored at three starting seeds. The same-source reversal denominator is 576. The all-sixteen denominator is 288. All rosters use held-out spellings. See README.md for the protocol.','',
          '| Model | Near known reversals | Near novel reversals | Far novel reversals | Near known strict | Near novel strict |','|---|---:|---:|---:|---:|---:|']
    for tag in ['parent','long-000-replay-640','long-000-fresh-640','long-110-fresh-640','long-110-replay-640','long-111-fresh-640']:
        text.append('| '+tag+' | '+table(out['test'][tag])+' |')
    text+=['','## Technical language and facts','','160 further updates on identical factual examples. The two nonzero weights add next-byte prediction on separate technical training modules. The 24,576 evaluation targets come from held technical docstrings.','','| Auxiliary weight | Bits per byte | Digit-group penalty (BPB) | Near known reversals | Near novel reversals | Near novel strict |','|---|---:|---:|---:|---:|---:|']
    for tag in ('0','0.05','0.25'):
        v=np.mean(list(out['vocab']['adapt-'+tag].values()),axis=0)
        d=out['adapt'][tag]
        counts=[sum(r[k][m] for r in d.values()) for k,m in [('near_known','reversals'),('near_novel','reversals'),('near_novel','strict')]]
        text.append(f'| {tag} | {v[0]:.3f} | {v[1]:.3f} | '+ ' | '.join(map(str,counts))+' |')
    text+=['','## Reproduction','','The first primary evaluation pool terminated after saving the training checkpoints. recover025.py replays missing panels directly from those files with smaller batches. All case counts come from completed evaluations. The reserved single-letter stress labels were changed before measurement after an overlap check rejected an initial choice.']
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
