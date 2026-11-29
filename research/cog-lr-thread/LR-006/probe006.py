from geometry006 import *
def run():
 a=np.load(ROOT/'episodes.npz');cs=np.load(ROOT/'candidate_sets.npz');ref=json.loads((ROOT/'exact_predictions.json').read_text());rng=np.random.default_rng(60605);rows=[];arrs={};t0=time.monotonic()
 for size in [6,8]:
  probes=(rng.random((len(ref),8,size,size))<.5).astype(np.uint8);ri=rng.integers(16,size=len(ref));arrs[f'probes{size}']=probes;arrs[f'random{size}']=ri
  for i,r in enumerate(ref):
   h=cs['h'][cs['offset'][i]:cs['offset'][i+1]];s=r['size'];q=a['q'][i,:s,:s];t=a['target'][i,:s,:s];truth=a['truth'][i];rec={'i':i,'size':size,'depth':int(truth[2])};
   if r['base']['unique']:
    for method in ['random','entropy','targeted']:rec[method]={**r['base'],'probe':-1}
   else:
    ans=output(h,q);g,c=groups(ans);opts=[];ents=[];utils=[]
    for d in [1,None]:
     for x in probes[i]:
      z=output(h,x,d);p,pc=groups(z);freq=pc/len(h);ents.append(float(-np.sum(freq*np.log2(freq))));joint=np.zeros((len(pc),len(c)),np.int32);np.add.at(joint,(p,g),1);utils.append(int(joint.max(1).sum()));opts.append(z)
    for method,idx in [('random',int(ri[i])),('entropy',int(np.argmax(ents))),('targeted',int(np.argmax(utils)))]:
     gg,rr,dd=truth;y=evolve(probes[i,idx%8],gg,rr,1 if idx<8 else dd);hh=h[(opts[idx]==y).all((1,2))];rec[method]=score(hh,q,t,truth);rec[method]['probe']=idx;assert rec[method]['retained']
   rows.append(rec)
   if (i+1)%512==0:print('probe',size,i+1,'seconds',round(time.monotonic()-t0,1),flush=True)
 np.savez_compressed(ROOT/'extension_probes.npz',**arrs);(ROOT/'extension_predictions.json').write_text(json.dumps(rows));summary={}
 for size in [6,8]:
  sub=[x for x in rows if x['size']==size];summary[str(size)]={}
  for method in ['random','entropy','targeted']:
   def summ(rr):
    ss=[x[method] for x in rr];return {'n':len(ss),'correct':sum(z['correct'] for z in ss),'unique':sum(z['unique'] for z in ss),'retained':sum(z['retained'] for z in ss),'probes':sum(z['probe']>=0 for z in ss),'mean_hypotheses':float(np.mean([z['n'] for z in ss])),'observed_output_cells':sum(z['probe']>=0 for z in ss)*size*size}
   summary[str(size)][method]={'all':summ(sub),'depth':{str(d):summ([x for x in sub if x['depth']==d]) for d in range(1,9)}}
 summary['seconds']=time.monotonic()-t0;(ROOT/'extension_summary.json').write_text(json.dumps(summary,indent=2));print({s:{k:v['all'] for k,v in z.items()} for s,z in summary.items() if isinstance(z,dict)},flush=True)
if __name__=='__main__':run()
