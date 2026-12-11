import sys
from pathlib import Path
import numpy as np, pandas as pd
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'src'))
r=root/'results'
from audit_oulad import KEY
from audit_splits import load_cohort,SEEDS,LANDMARKS
from audit_forward import calendar_bounds,forward_folds
from splits import partitions
from run_baselines import hazard,LABEL,sigmoid,metrics
from run_calibration import fit_logistic,logit,isotonic
from run_boosted_trees import classifiers
raw=next((root/'data').rglob('courses.csv')).parent
base=load_cohort(raw)
bounds=calendar_bounds(pd.read_csv(raw/'courses.csv'),base)
data=pd.read_csv(r/'features/landmark_features.csv.gz')
cols=[c for c in data if c not in KEY+[LABEL]]
reduced=[c for c in cols if not c.startswith('vle_week_')]
assert len(cols)==19 and len(reduced)==13
data=data.merge(base[KEY].assign(idx=np.arange(len(base))),on=KEY,validate='many_to_one')
keys=['protocol','heldout','seed','landmark']+KEY+[LABEL]
ref=pd.read_csv(r/'baselines/boosted_predictions.csv.gz',usecols=keys+['lightgbm_hazard']).set_index(keys)
assert ref.index.is_unique
frames=[];audit=[];imp=[];rng=np.random.default_rng(1211)
groups={'weekly':[c for c in cols if c.startswith('vle_week_')],'assessment':[c for c in cols if 'assessment' in c],'pre_course':[c for c in cols if c.startswith('pre_course')],'volume':['vle_clicks','vle_active_days'],'recency':[c for c in cols if c.startswith(('vle_days','vle_inactive','vle_no_'))]}
assert sum(map(len,groups.values()))==18
for proto,domain,_,source,test in forward_folds(base,bounds,30):
 if not len(source):continue
 proto='forward_'+proto;held='_'.join(domain)
 t=data[data.idx.isin(test)].copy()
 t42=t[t.landmark==42].copy()
 models=[]
 for seed in SEEDS:
  parts=partitions(base,source,seed)
  train=data[data.idx.isin(parts['fit'])]
  cal=data[data.idx.isin(parts['probability_calibration'])].copy()
  assert set(train.id_student).isdisjoint(cal.id_student) and set(t.id_student).isdisjoint(set(train.id_student)|set(cal.id_student))
  clf=classifiers(seed)[1].fit(train[cols],train[LABEL]);models.append(clf)
  t['lightgbm']=clf.predict_proba(t[cols])[:,1]
  cal['p']=clf.predict_proba(cal[cols])[:,1]
  t['protocol']=proto;t['heldout']=held;t['seed']=seed
  orig=ref.reindex(t.set_index(keys).index).lightgbm_hazard.to_numpy()
  np.testing.assert_allclose(t.lightgbm,orig,rtol=1e-7,atol=1e-10)
  t['reduced']=hazard(train,t,reduced)
  for day in LANDMARKS:
   a=cal[cal.landmark==day];b=t[t.landmark==day].copy()
   cy=a[LABEL].to_numpy();cp=a.p.to_numpy();p=b.lightgbm.to_numpy()
   coef=fit_logistic(cp,cy,ridge=.01)
   if coef is None:assert np.unique(cy).size==1
   b['platt']=sigmoid(coef[0]+coef[1]*logit(p)) if coef is not None else (cy.sum()+.5)/(len(cy)+1)
   b['isotonic']=isotonic(cp,cy,p)
   audit.append([proto,held,seed,day,len(a),cy.sum(),coef is None,np.max(abs(t.lightgbm-orig))])
   frames.append(b[keys+['lightgbm','reduced','platt','isotonic']])
 y=t42[LABEL].to_numpy()
 if len(np.unique(y))==2:
  def score(z):return metrics(y,np.mean([m.predict_proba(z[cols])[:,1] for m in models],axis=0),False,.5)['roc_auc']
  auc=score(t42)
  for group,names in groups.items():
   for j in range(5):
    z=t42.copy();z[names]=z[names].to_numpy()[rng.permutation(len(z))]
    imp.append([proto,held,group,j,auc,auc-score(z)])
 print(proto,held,flush=True)
x=pd.concat(frames,ignore_index=True)
assert len(x)==len(ref) and not x.duplicated(keys).any()
x.to_csv('private_scores.csv.gz',index=False)
pd.DataFrame(audit,columns=['protocol','heldout','seed','day','cal_rows','cal_events','constant_platt','max_raw_error']).to_csv('calibration_audit.csv',index=False)
pd.DataFrame(imp,columns=['protocol','heldout','group','repeat','auc','drop_auc']).to_csv('group_stability.csv',index=False)
print('matched',len(x))
