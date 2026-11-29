from train_compact import *
kind=sys.argv[1];r=int(sys.argv[2]);m=GRUControl() if kind=='GRU' else NativeLR(kind);tag=f'{kind}_r{r}';m.load_state_dict(torch.load(ROOT/f'{tag}.pt',weights_only=True));m.eval();ds=[0,1,2,4,8] if r==4 else [0];
rows=[]; start=time.perf_counter()
with torch.no_grad():
 for depth in ds:
  for hop in range(1,6):
   rng=np.random.default_rng(773000+hop)
   for i in range(0,256,32):
    x,y,_=episodes(rng,32,hop);t=time.perf_counter();p=m(x,depth,audit=True);dt=time.perf_counter()-t
    z=m(x[:,-5:],depth,audit=True)
    c=x.clone(); c[:,3],c[:,7]=x[:,7].clone(),x[:,3].clone();cmap=torch.zeros((len(x),8),dtype=torch.long);cmap.scatter_(1,c[:,1:33:4]-65,c[:,3:33:4]-65);cy=c[:,-3]-65
    for _ in range(hop):cy=cmap.gather(1,cy[:,None])[:,0]
    cy=cy+65;cp=m(c,depth,audit=True); pp=p[:,65:73].argmax(-1)+65;zz=z[:,65:73].argmax(-1)+65;cc=cp[:,65:73].argmax(-1)+65
    for j in range(len(x)):
     rows.append(dict(depth=depth,hop=hop,i=i+j,target=int(y[j]),pred=int(pp[j]),full_pred=int(p[j].argmax()),query_pred=int(zz[j]),counter_target=int(cy[j]),counter_pred=int(cc[j]),loss=float(-p[j].log_softmax(-1)[y[j]]),ms=dt*1000/len(x)))
 # no retained source state writes by assertion in every HH/U forward above
(ROOT/f'{tag}_predictions.json').write_text(json.dumps(rows,separators=(',',':')))
for d in ds:
 rr=[a for a in rows if a['depth']==d]; cf=[a for a in rr if a['target']!=a['counter_target']];print(tag,d,'correct',sum(a['target']==a['pred'] for a in rr),'/',len(rr),'query',sum(a['target']==a['query_pred'] for a in rr),'pred_change',sum(a['pred']!=a['query_pred'] for a in rr),'counter',sum(a['counter_pred']==a['counter_target'] for a in cf),'/',len(cf),'cf_change',sum(a['pred']!=a['counter_pred'] for a in cf),flush=True)
print('elapsed',time.perf_counter()-start,flush=True)
