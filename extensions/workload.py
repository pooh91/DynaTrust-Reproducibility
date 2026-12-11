import sys
from pathlib import Path
import numpy as np, pandas as pd
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'src'))
r=root/'results'
from audit_fairness import flags,KEY,LABEL
from audit_forward import calendar_bounds,forward_folds
from audit_splits import load_cohort,SEEDS
from splits import partitions
raw=next((root/'data').rglob('courses.csv')).parent
base=load_cohort(raw)
bounds=calendar_bounds(pd.read_csv(raw/'courses.csv'),base)
counts=[]
for protocol,domain,_,source,test in forward_folds(base,bounds,30):
 if not len(source):continue
 for seed in SEEDS:
  seen=set(base.iloc[test].id_student)
  for part,idx in partitions(base,source,seed).items():
   ids=set(base.iloc[idx].id_student)
   assert not ids.intersection(seen)
   seen.update(ids)
   counts.append([protocol,'_'.join(domain),seed,part,len(idx),len(ids)])
assert len(counts)==550
pd.DataFrame(counts,columns='protocol heldout seed partition registrations students'.split()).to_csv('partitions.csv',index=False)
k=KEY+[LABEL,'heldout']
def read(name,cols):
 a=pd.read_csv(r/'baselines'/(name+'.csv.gz'),usecols=k+['protocol','landmark']+cols)
 return a.query("protocol=='forward_new_module' and landmark==42").groupby(k)[cols].mean()
x=read('predictions',['logistic_hazard','recency']).join(read('boosted_predictions',['lightgbm_hazard'])).reset_index()
assert x.notna().all().all() and x[LABEL].sum()==139
out=[]
for b in [1,2,5,10,20]:
 for m in ['lightgbm_hazard','logistic_hazard','recency']:
  n=tp=0
  for _,g in x.groupby('heldout'):
   z=int(np.ceil(len(g)*b/100))
   n+=z
   tp+=flags(g[m].to_numpy(),z/len(g))@g[LABEL].to_numpy()
  for minutes in [5,10,15]:
   for effect in [0,.05,.1,.2]:
    out.append([b,m,n,tp,n-tp,n*minutes/60,n*minutes/60*30,tp*effect])
  print(b,m,n,tp)
df=pd.DataFrame(out,columns='budget model reviews detected other_reviews hours cost_at_30_per_hour hypothetical_prevented'.split())
df['minutes']=np.tile(np.repeat([5,10,15],4),15)
df['assumed_effect']=np.tile([0,.05,.1,.2],45)
df.to_csv('workload_scenarios.csv',index=False)
x=x.merge(pd.read_csv(raw/'studentInfo.csv',usecols=KEY+['disability']),on=KEY,validate='one_to_one')
a=flags(x.logistic_hazard.to_numpy())
ev=x[LABEL].to_numpy()==1
u,inv=np.unique(x.id_student[ev],return_inverse=True)
w=np.vstack([np.ones(len(u)),np.random.default_rng(1211).exponential(size=(1000,len(u)))])[:,inv]
def rate(g):
 mask=x.disability.to_numpy()[ev]==g
 return w[:,mask]@a[ev][mask]/w[:,mask].sum(axis=1)
y=rate('Y'); n=rate('N')
d=y-n
print(y[0],n[0],d[0],np.quantile(d[1:],[.025,.975]))
pd.DataFrame([[y[0],n[0],d[0],*np.quantile(d[1:],[.025,.975])]],columns=['Y','N','Y_minus_N','lo95','hi95']).to_csv('disability_recall.csv',index=False)

