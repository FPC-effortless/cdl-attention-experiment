import json,hashlib,zipfile,itertools,collections,re,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=collections.Counter()
def parse(pair):
 a,b=[''.join(map(chr,x)) for x in pair];assert a[:-3]==b[:-3] and a[-3]=='?' and b[-3]=='?' and a[-1]==':' and b[-1]==':'
 m={}
 for s in a[:-3].split(';')[:-1]:assert len(s)==2 and s[0] not in m;m[s[0]]=ord(s[1])
 assert a[-2]!=b[-2];y=[m[a[-2]],m[b[-2]]];assert y[0]!=y[1];report['targets_reconstructed']+=2
 return tuple(sorted((int(k),v-65) for k,v in m.items())),y

def check_preds(row,y):
 p=np.asarray(row.get('pred',row.get('prediction')));y=np.asarray(y);assert p.shape==y.shape and p.shape[-1]==2
 good=p==y;assert int(good.sum())==row['answers'];assert int(good.all(1).sum())==row['pairs'];assert int((p[:,0]!=p[:,1]).sum())==row.get('switches',row.get('changed'));report['predictions_recounted']+=p.size
 return good.all(1)

def check_transfer(row,rows):
 y=[r['y'] for r in rows];g=check_preds(row['original'],y)
 if 'counterfactual' in row:
  cy=[r['cy'] for r in rows];cg=check_preds(row['counterfactual'],cy);assert int((g&cg).sum())==row['paired_both']

for n in ['PREFIT.sha256','PROBE_PREFIT.sha256','TRANSFER_PREFIT.sha256','MIX_PREFIT.sha256']:
 for line in (P/n).read_text().splitlines():s,k=line.split(maxsplit=1);assert sha(P/k.strip())==s;report['prefit_hashes']+=1
z=zipfile.ZipFile('/mnt/data/COG_THINK_HH_U_001_EVIDENCE.zip');m=json.loads(z.read('SHA256SUMS.json'));assert z.testzip() is None
for k,v in m.items():assert hashlib.sha256(z.read(k)).hexdigest()==v;report['original_001_hashes']+=1
z=zipfile.ZipFile(P.parent/'COG_THINK_HH_U_002D_DIAGNOSTIC.zip');m=json.loads(z.read('SHA256SUMS.json'));assert z.testzip() is None
for k,v in m.items():assert hashlib.sha256(z.read(k)).hexdigest()==v;report['002D_hashes']+=1
# Independent original data reconstruction and canonical split verification.
d=np.load(P/'lookup.npz');train=set();dev=set()
for a,y in zip(d['train'].reshape(-1,2,9),d['target'].reshape(-1,2)):
 k,t=parse(a);assert list(y)==t;train.add(k)
for a,y in zip(d['dev'],d['devtarget']):k,t=parse(a);assert list(y)==t;dev.add(k)
assert not train&dev;report['direct_unique_train_worlds']=len(train);report['direct_dev_worlds']=len(dev)
for p in (P/'runs').glob('*/receipt.json'):
 r=json.loads(p.read_text());assert r['steps']==512 and r['targets']==512*32 and r['language_targets']==512*64;assert sha(p.parent/'weights.safetensors')==r['weights_sha'] and sha(p.parent/'resume.pt')==r['resume_sha'];assert r['reload_prediction_parity'];report['direct_terminal_checkpoints']+=1
 for s in json.loads((p.parent/'results.json').read_text()).values():check_preds(s,d['devtarget'])
# Probe target order is the canonical enumeration, sorted by key indices then values.
y=[]
for a,b in itertools.combinations(range(8),2):
 for va,vb in itertools.permutations(range(8),2):
  if int.from_bytes(hashlib.sha256(bytes([a,b,va,vb])).digest()[:4],'big')%5==0:y.append([65+va,65+vb])
assert len(y)==301
for p in (P/'probes').glob('*/result.json'):
 r=json.loads(p.read_text());assert sha(p.parent/'weights.safetensors')==r['checkpoint_sha'];report['probe_terminal_checkpoints']+=1
 for v in r['panels'].values():check_preds(v,y)
transfer=json.loads((P/'transfer_panels.json').read_text());mx=json.loads((P/'mixed_panels.json').read_text());
for name,rows in transfer.items():
 for r in rows:
  for xx,yy in [('x','y'),('cx','cy')]:k,t=parse(r[xx]);assert len(k)==int(name) and t==r[yy]
for r in json.loads((P/'transfer.json').read_text()):check_transfer(r,transfer[str(r['records'])]);report['transfer_conditions']+=1
trainmix=set();testmix=set()
for name,rows in mx['train'].items():
 for r in rows:k,t=parse(r['x']);assert len(k)==int(name) and t==r['y'];assert k not in trainmix;trainmix.add(k)
for name,rows in mx['test'].items():
 for r in rows:
  for xx,yy in [('x','y'),('cx','cy')]:
   if xx in r:k,t=parse(r[xx]);assert t==r[yy] and k not in trainmix;testmix.add(k)
for p in (P/'mixed').glob('*/result.json'):
 r=json.loads(p.read_text());assert r['steps']==1024 and sha(p.parent/'weights.safetensors')==r['checkpoint_sha'];report['mixed_terminal_checkpoints']+=1
 for k,v in r['panels'].items():check_transfer(v,mx['test'][k])
report['mixed_train_unique']=len(trainmix);report['mixed_test_unique']=len(testmix)
assert report['direct_terminal_checkpoints']==6 and report['probe_terminal_checkpoints']==24 and report['mixed_terminal_checkpoints']==12
report['engineering_conditions']=len(json.loads((P/'preflight.json').read_text()));assert report['engineering_conditions']==18
(P/'AUDIT.json').write_text(json.dumps(dict(report),indent=2));print(json.dumps(dict(report),indent=2))
