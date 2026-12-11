
"""Train an inactivity forecast on OULAD and score held-out KU Leuven ALPACAS."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_baselines import LABEL, hazard, metrics
from forward_intervals import weighted_auc

FEATURES=["week","recency","active7","hits7","active28"]

def source_rows(path):
    raw=pd.read_csv(path,usecols=["code_module","code_presentation","id_student","date","sum_click"],
                    dtype={"id_student":"int32","date":"int16","sum_click":"int32"})
    raw=raw.loc[raw.sum_click.gt(0)]
    output=[]
    for _, logs in raw.groupby(["code_module","code_presentation"]):
        first,last=int(logs.date.min()),int(logs.date.max())
        students,idx=np.unique(logs.id_student,return_inverse=True)
        hits=np.zeros((len(students),last-first+1),dtype=np.int32)
        np.add.at(hits,(idx,logs.date.to_numpy()-first),logs.sum_click.to_numpy())
        for week in range(4,10):
            cutoff=week*7
            if cutoff+7>hits.shape[1]:
                continue
            active=hits[:,:cutoff]>0
            seen=active.any(axis=1)
            active=active[seen]
            dayframe=hits[seen]
            output.append(pd.DataFrame(dict(week=week,recency=np.argmax(active[:,::-1],axis=1),
                active7=active[:,-7:].sum(axis=1),hits7=dayframe[:,cutoff-7:cutoff].sum(axis=1),
                active28=active[:,-28:].sum(axis=1),
                **{LABEL:((dayframe[:,cutoff:cutoff+7].sum(axis=1))==0).astype(int)})))
    return pd.concat(output,ignore_index=True)

def run(oulad,alpacas,out):
    source=source_rows(oulad)
    ku=pd.read_csv(alpacas,names=["year","course",*FEATURES,LABEL,"published_id"])
    target=ku.loc[ku.year.eq(2021)].copy()
    local=ku.loc[ku.year.lt(2021)].copy()
    for d in (source,target,local):
        d["log_recency"]=np.log1p(d.recency)
        d["log_hits7"]=np.log1p(d.hits7)
    cols=["week","log_recency","active7","log_hits7","active28"]
    target["oulad_to_ku_leuven"]=hazard(source,target,cols)
    target["ku_leuven_within"]=hazard(local,target,cols)
    models=["oulad_to_ku_leuven","ku_leuven_within","recency"]
    y=target[LABEL].to_numpy()
    _,idx=np.unique(target.published_id,return_inverse=True)
    rng=np.random.default_rng(2026)
    auc=[]
    for n in range(0,1001,20):
        weights=rng.exponential(size=(min(20,1001-n),idx.max()+1))
        if not n:weights[0]=1
        auc.append(np.column_stack([weighted_auc(target[m].to_numpy(),y,weights[:,idx]) for m in models]))
    auc=np.concatenate(auc)
    data=[]
    for j,m in enumerate(models):
        a,b=np.quantile(auc[1:,j],[.025,.975])
        score=metrics(y,target[m].to_numpy(),m!="recency",source[LABEL].mean())
        data.append(dict(model=m,n=len(target),events=int(y.sum()),auroc_lower=a,auroc_upper=b,**score))
    for j in (1,2):
        delta=auc[:,0]-auc[:,j]
        print(models[0],"minus",models[j],delta[0],np.quantile(delta[1:],[.025,.975]))
    out.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(data)
    result.to_csv(out/"transfer_metrics.csv",index=False)
    print(f"OULAD training landmarks: {len(source)}, events: {int(source[LABEL].sum())}; KU Leuven local training: {len(local)}")
    print(result.round(4).to_string(index=False))
    pd.DataFrame([dict(oulad_training=len(source),oulad_inactive=int(source[LABEL].sum()),
                       ku_training=len(local),ku_test=len(target),ku_test_inactive=int(y.sum()),
                       published_test_ids=int(idx.max()+1))]).to_csv(out/"cohort_counts.csv",index=False)
    diffs=[]
    for j in (1,2):
        delta=auc[:,0]-auc[:,j]
        lo,hi=np.quantile(delta[1:],[.025,.975])
        diffs.append(dict(model=models[0],comparator=models[j],auroc_difference=delta[0],lower_95=lo,upper_95=hi))
    pd.DataFrame(diffs).to_csv(out/"paired_auroc.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("oulad","alpacas","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))

