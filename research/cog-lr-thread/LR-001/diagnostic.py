from train_compact import *
from collections import Counter
results={}
for kind in ['HH','U']:
 m=NativeLR(kind);m.load_state_dict(torch.load(ROOT/f'{kind}_r4.pt',weights_only=True));m.eval();rr={};
 for depth in [0,4]:
  rows=[]
  with torch.no_grad():
   for hop in range(1,6):
    rng=np.random.default_rng(773000+hop)
    for _ in range(8):
     x,y,k=episodes(rng,32,hop);p=m(x,depth,True);q=m(x[:,-5:],depth,True)
     c=x.clone();c[:,3],c[:,7]=x[:,7].clone(),x[:,3].clone();cf=m(c,depth,True)
     pp=p[:,65:73].softmax(-1);qp=q[:,65:73].softmax(-1);cp=cf[:,65:73].softmax(-1)
     for j in range(len(x)):
      rows.append([float((pp[j]-qp[j]).abs().sum()/2),float((pp[j]-cp[j]).abs().sum()/2),float(pp[j,y[j]-65]),float(qp[j,y[j]-65]),float(pp[j].max()),float((p[j]-q[j]).norm()),float((p[j]-cf[j]).norm())])
  arr=np.asarray(rows); rr[str(depth)]={'n':len(rows),'mean_probability_total_variation_context_removal':float(arr[:,0].mean()),'mean_probability_total_variation_counterfactual':float(arr[:,1].mean()),'mean_correct_class_probability':float(arr[:,2].mean()),'mean_query_only_correct_class_probability':float(arr[:,3].mean()),'mean_max_class_probability':float(arr[:,4].mean()),'mean_l2_full_logit_difference_context_removal':float(arr[:,5].mean()),'mean_l2_full_logit_difference_counterfactual':float(arr[:,6].mean())}
 results[kind]=rr
print(json.dumps(results,indent=2));(ROOT/'diagnostic.json').write_text(json.dumps(results,indent=2))
