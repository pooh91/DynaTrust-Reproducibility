import sys
from pathlib import Path
import numpy as np, pandas as pd
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'src'))
r=root/'results'
from run_missing_assessments import rebuild_assessments
from run_vle_robustness import rebuild
from build_landmarks import assessment_data
from audit_splits import load_cohort,SEEDS
from audit_forward import calendar_bounds,forward_folds
from splits import partitions
from audit_oulad import KEY
from run_baselines import hazard,LABEL,metrics
raw=next((root/'data').rglob('courses.csv')).parent
base=load_cohort(raw)
rows=pd.read_csv(r/'features/landmark_features.csv.gz')
cols=[c for c in rows if c not in KEY+[LABEL]]
rows=rows.merge(base[KEY].assign(idx=np.arange(len(base))),on=KEY,validate='many_to_one')
t=rows.loc[rows.landmark.eq(42)].copy()
schedule,attempts=assessment_data(raw)
variants={'clean':t}
seeds=range(2026,2031)
for s in seeds:
 variants['assessment_'+str(s)]=rebuild_assessments(t,attempts.loc[np.random.default_rng(s).random(len(attempts))>=.3])
keys=KEY+['date']
gen={s:np.random.default_rng(s) for s in seeds}
parts=[]
for a in pd.read_csv(raw/'studentVle.csv',usecols=keys+['sum_click'],chunksize=500000):
 a=a.loc[a.date.le(42)].copy()
 if a.empty:continue
 v=a.sum_click.to_numpy()
 for s,b in gen.items():
  u=b.random(len(a)); thin=v
  for j in (10,20,30):thin=b.binomial(thin,(100-j)/(110-j))
  a['vle_'+str(s)]=np.where(u>=.30,v,0)
  a['thin_'+str(s)]=thin
 parts.append(a.groupby(keys).sum())
daily=pd.concat(parts).groupby(level=list(range(4))).sum().reset_index()
pd.testing.assert_frame_equal(t.reset_index(drop=True),rebuild(t,daily,'sum_click',schedule,attempts).reset_index(drop=True))
for s in seeds:
 for m in ('vle','thin'):
  k=m+'_'+str(s)
  variants[k]=rebuild(t,daily,k,schedule,attempts)
out=[]
bounds=calendar_bounds(pd.read_csv(raw/'courses.csv'),base)
for protocol,domain,_,source,test in forward_folds(base,bounds,30):
 if protocol!='new_module' or not len(source):continue
 target=pd.concat([v.loc[v.idx.isin(test)].assign(variant=k) for k,v in variants.items()],ignore_index=True)
 for seed in SEEDS:
  tr=rows.loc[rows.idx.isin(partitions(base,source,seed)['fit'])]
  target['p']=hazard(tr,target,cols)
  for k,g in target.groupby('variant'):
   a=metrics(g[LABEL].to_numpy(),g.p.to_numpy(),True,.5)
   out.append([domain[0]+'_'+domain[1],seed,k,a['roc_auc'],a['recall_at_10pct']])
df=pd.DataFrame(out,columns=['fold','fit_seed','scenario','auc','recall'])
df.to_csv('loss_by_fold.csv',index=False)
z=df.groupby(['scenario','fold'])[['auc','recall']].mean().groupby(level=0).mean()
for m,f in [('assessment','missing_assessment'),('vle','vle_missing'),('thin','vle_thinned')]:
 a=pd.read_csv(r/('robustness/'+f+'_macro_metrics.csv')).query("protocol=='forward_new_module' and landmark==42 and drop_pct==30").iloc[0]
 np.testing.assert_allclose(z.loc[m+'_2026'],[a.roc_auc,a.recall_at_10pct],atol=1e-7)
z.to_csv('loss_summary.csv')
print(z)
