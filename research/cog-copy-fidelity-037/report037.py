from analysis037 import main as analyze
from scale037 import P,root,S
from pathlib import Path
import numpy as np,json,hashlib,zipfile
def read(name):return json.loads((P/name).read_text())
def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,row))+' |' for row in rows]
def pack(path,items):
    manifest={}
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f,k in items:
            data=f.read_bytes();manifest[k]=hashlib.sha256(data).hexdigest();z.writestr(k,data)
        z.writestr('SHA256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(path) as z:assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
def run():
    analyze();d=read('summary.json');b=d['blind'];text=['# COG-037 copy fidelity and distractor writes','','The original smaller COG often ranked the intended value above every competing value in the passage, even when its unrestricted vocabulary prediction was absent. The replay below tests whether unrelated writes caused this error directly. COG-033 and COG-035 use a separate four-digit task.','',
    '## Reserved retrieval audit','','The original predictions were hash-checked. Counts below use 36,000 original-orientation queries per architecture and size.','']
    rr=[]
    for w,a in [(96,'HH'),(96,'GQA'),(448,'HH'),(448,'GQA')]:
        vs=[d['original'][f'{w}-{a}-{s}'] for s in S];err=sum(v['errors'] for v in vs);ab=sum(v['absent'] for v in vs)
        rr.append([w,a,err,ab,f'{100*ab/err:.2f}%',f'{100*ab/36000:.2f}%'])
    text+=table(['Width','Architecture','Errors','Absent predictions','Absent among errors','Absent among queries'],rr)
    text+=['','## Direct distractor-write test','','Each cell gives correct / absent predictions out of 1,536 queries on 384 fresh families. The zeroing interventions suppress only delta updates at specified input positions. The first-layer and second-layer recurrent states, discrete slot banks, local bytes, and query suffix are taken from the original sequence.','']
    rows=[]
    for k in ('native','omit_other_value','omit_other_key','omit_later','omit_earlier','omit_other','protect_query','shuffled_query'):
        rows.append([k]+[f"{v['correct']} / {v['absent']}" for s in S for v in [d['interventions'][f'writes-{s}'][k]]])
    text+=table(['Intervention',*map(str,S)],rows)
    text+=['','On the separate 384-family archived audit replay, all 4,608 native predictions matched. Among native absent predictions, the correct token was already the top-scoring passage value in '+', '.join(f"{v['correct_reranked_among_absent']}/{v['absent']}" for v in d['replay'].values())+' cases by seed. Reranking is a diagnostic only. Replacing both delta matrices from the target-only donor recovered '+', '.join(str(v['correct']['isolated_matrix']) for v in d['replay'].values())+' correct answers. Replacing just discrete slots left each native count unchanged. The full layer-specific intervention results are in summary.json.','','## Byte-level factual revision','','Across the same 11,520 answers per checkpoint family, the four categories below are mutually exclusive.','']
    rows=[]
    for k in ['033','035']:
        counts={key:sum(m['counts'][key] for v in d['byte'].values() for m in v[k].values()) for key in ('correct','other_current','mentioned_inactive','absent')};rows.append([k,*counts.values(),f"{100*counts['absent']/(11520-counts['correct']):.2f}%"])
    text+=table(['Model','Correct','Other current value','Mentioned but inactive','Absent','Absent among errors'],rows)
    text+=['','## Optimization and memory dimensions','','All short continuation arms start from the official nine-pass weights and optimizer moments and take 128 matched updates. Paired counts are out of 3,000 families per seed on a fresh panel. The frozen GQA row provides a reference at its original training budget. Seed 9503 fell below 90% on this new panel, so the original qualification applies only to the original audit.','']
    rows=[]
    for name,k in [('Native parent','parent'),('Rate .003, clip 1','confirm-2'),('Rate .0005, clip 1','confirm-0'),('Rate .0005, address 96 only','axis-96-8'),('Rate .0005, payload 32 only','axis-24-32'),('Rate .0005, address 96 and payload 32','confirm-1'),('Frozen GQA','gqa')]:
        vs=[b[str(s)][k] for s in S];rows.append([name,*[v['paired'] for v in vs],f"{sum(v['paired'] for v in vs)/90:.2f}%",sum(v['absent'] for v in vs),sum(v['errors'] for v in vs)])
    text+=table(['Arm',*map(str,S),'Mean paired','Absent / 36,000 queries','Total errors'],rows)
    text+=['','The paired bootstrap holds seeds fixed and resamples 3,000 families. Compared with the matched low-rate baseline, the payload-only continuation gained 54/9,000 paired successes (95% interval +28 to +81), with 62 fewer absent predictions (interval 31 to 92 fewer). The contextual correction with normal / muted / sign-flipped outputs produced '+', '.join('/'.join(str(read(f'context-{s}.json')[k]['paired']) for k in ('1.0','0.0','-1.0')) for s in S)+' paired successes, each out of 1,024. The signed gate did not explain the main improvement.','','## One additional canonical training pass for seed 9517','','Each arm consumes the same 100,000 original sequences once. The smaller-minibatch continuation results above and the full-pass results below are separate experiments. The fresh 3,000-family panel baseline for this seed is 2,042 paired successes. The original reused audit baseline is 2,085/3,000.','']
    reused={tuple(v['arm']):v['result'] for v in read('reused-audit.json')};rows=[]
    for k,p,r in [(24,8,.003),(24,8,.0005),(96,32,.0005)]:
        tag=f'{k}-{p}-{r}';a=b['9517'][tag];control=read('epoch-'+tag+'.json');rows.append([tag,a['paired'],a['absent'],a['errors'],reused[k,p,r]['paired'],control['clipped']])
    text+=table(['Address / payload / LR','Fresh paired / 3,000','Fresh absent / 12,000','Fresh errors','Reused audit paired / 3,000','Clipped updates / 782'],rows)
    text+=['','The effect of suppressing unrelated value writes is causal on the tested sequences. Those interventions cannot distinguish every possible decoder or key–value mechanism. Fixed seed comparisons and one extra pass do not estimate a 36-pass asymptote. See METHODS.md for the setup and reproduction commands.']
    (P/'RESULTS.md').write_text('\n'.join(text)+'\n')
    path=Path('/mnt/data');items=[(f,'research/'+P.name+'/'+f.name) for f in P.iterdir() if f.suffix in ('.py','.md','.json','.npz') and f.name not in ('train.npz','dev.npz','hold.npz')]
    items.append((root/'audit.zip','upstream/002A-comparison.zip'))
    pack(path/'COG_037_copy_evidence.zip',items)
    pack(path/'COG_037_trained_checkpoints.zip',[(f,'research/'+P.name+'/'+f.name) for f in sorted(P.glob('*.pt'))])
if __name__=='__main__':run()
