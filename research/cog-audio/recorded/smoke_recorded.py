"""Engineering test only; creates fake 44.1 kHz WAV tracks, not real audio training."""
import tempfile,pathlib,json,subprocess,sys,numpy as np,soundfile as sf
from recorded_train import SR,STEMS,ARMS
with tempfile.TemporaryDirectory() as tmp:
 root=pathlib.Path(tmp);rng=np.random.default_rng(313);n=SR//3;t=np.arange(n)/SR
 for part in ['train_a','dev_a']:
  p=root/'train'/part;p.mkdir(parents=True)
  for j,s in enumerate(STEMS):
   q=(.05*np.sin(2*np.pi*(j+2)*110*t)+.005*rng.standard_normal(n)).astype('float32');sf.write(p/(s+'.wav'),np.stack([q,.7*q],1),SR,subtype='FLOAT')
 m=root/'split.json';m.write_text(json.dumps(dict(train=['train/train_a'],dev=['train/dev_a'])))
 for arm in ARMS:
  d=root/arm;subprocess.run([sys.executable,'recorded_train.py','--root',str(root),'--manifest',str(m),'--arm',arm,'--seed','11','--steps','1','--seconds','.25','--batch','1','--device','cpu','--out',str(d)],check=True);r=json.loads((d/'report.json').read_text());assert r['steps']==1 and r['evaluations'][0]['dev']['mean_active_source_si_sdr'] is not None;print('SMOKE PASS',arm,r['params'],flush=True)
