from train_compact import *
correct=total=changed=0
for hop in range(1,6):
 x,y,_=episodes(np.random.default_rng(773000+hop),256,hop)
 def solve(x):
  m=torch.zeros((len(x),8),dtype=torch.long);m.scatter_(1,x[:,1:33:4]-65,x[:,3:33:4]-65);q=x[:,-3]-65
  for _ in range(hop):q=m.gather(1,q[:,None])[:,0]
  return q+65
 pred=solve(x);correct+=int((pred==y).sum());total+=len(x)
 c=x.clone();c[:,3],c[:,7]=x[:,7].clone(),x[:,3].clone();cp=solve(c);changed+=int((cp!=y).sum())
assert correct==total==1280 and changed==782
print({'oracle_correct':correct,'n':total,'changed_counterfactual_targets':changed})
