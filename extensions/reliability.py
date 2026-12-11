import sys
from pathlib import Path
import numpy as np, pandas as pd
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'src'))
r=root/'results'
from run_calibration import fit_logistic
keys=['heldout','landmark','id_student','withdrawal_next_7_days']
def read(file,cols):
 a=pd.read_csv(r/(file+'.csv.gz'),usecols=keys+['protocol','seed']+cols)
 a=a[a.protocol=='forward_new_module']
 assert a.groupby(keys).size().eq(5).all()
 return a.groupby(keys)[cols].mean()
x=read('baselines/predictions',['logistic_hazard','source_prevalence']).join(read('baselines/boosted_predictions',['lightgbm_hazard'])).join(read('calibration/calibrated_predictions',['raw','platt','isotonic'])).reset_index()
assert not x.isna().any().any() and np.allclose(x.raw,x.logistic_hazard)
rng=np.random.default_rng(1211)
out=[]
models=['raw','lightgbm_hazard','platt','isotonic']
for day,g in x.groupby('landmark'):
 ids,inv=np.unique(g.id_student,return_inverse=True)
 parts=[]
 for pos in g.groupby('heldout').indices.values():
  t=g.iloc[pos]; y=t.withdrawal_next_7_days.to_numpy(dtype=float)
  loss=(t[models+['source_prevalence']].to_numpy()-y[:,None])**2
  co=[]
  for m in models:
   a=fit_logistic(t[m].to_numpy(),y,True); b=fit_logistic(t[m].to_numpy(),y)
   co.append([np.nan if a is None else a[0],np.nan if b is None else b[1]])
  parts.append((inv[pos],loss,np.array(co),y.var()))
 draws=[]
 for k in range(20):
  w=rng.exponential(size=(50,len(ids)))
  if k==0:w=np.vstack([np.ones(len(ids)),w])
  values=[]
  for idx,loss,co,v in parts:
   z=w[:,idx]@loss
   values.append(1-z[:,:4]/z[:,4:])
  draws.append(np.mean(values,axis=0))
 bs=np.vstack(draws)
 joint=np.array([a[2] for a in parts])
 for j,m in enumerate(models):
  ci=np.percentile(bs[1:,j],[2.5,97.5])
  target=np.mean([1-l[:,j].mean()/v for _,l,_,v in parts if v>0])
  out.append([day,m,len(parts),bs[0,j],*ci,target,*np.nanmean(joint[:,j],axis=0),*np.isfinite(joint[:,j]).sum(axis=0)])
df=pd.DataFrame(out,columns='day model folds source_skill lo95 hi95 retrospective_target_skill intercept slope n_intercept n_slope'.split())
df.to_csv('ensemble_calibration.csv',index=False)
print(df.tail(4).to_string())
assert np.allclose(df.iloc[-4:-2].source_skill,[-.1312418,-.2523473],atol=1e-6)

