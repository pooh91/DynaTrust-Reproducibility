
"""Summarize Day 42 within-institution variation in the matched forward forecasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audit_oulad import KEY
from run_baselines import LABEL, metrics
from matched_day42_workload import MODELS

def run(folder, out):
    keys=["protocol","heldout","landmark","seed",*KEY,LABEL]
    frames=[]
    for filename, cols in (("predictions",MODELS[1:]),("boosted_predictions",MODELS[:1])):
        d=pd.read_csv(folder/(filename+".csv.gz"),usecols=keys+cols)
        frames.append(d.loc[d.protocol.str.startswith("forward_") & d.landmark.eq(42)])
    d=frames[0].merge(frames[1],on=keys,how="outer",indicator=True,validate="one_to_one")
    if not d._merge.eq("both").all() or d[MODELS].isna().any().any():
        raise ValueError("Prediction cohorts differ")
    d=d.drop(columns="_merge").groupby([x for x in keys if x!="seed"],as_index=False).mean()
    rows=[]
    for (protocol,held,term,module),fold in d.groupby(["protocol","heldout","code_presentation","code_module"]):
        y=fold[LABEL].to_numpy()
        for model in MODELS:
            m=metrics(y,fold[model].to_numpy(),False,.5)
            rows.append(dict(protocol=protocol,heldout=held,term=term,module=module,model=model,
                             registrations=len(y),withdrawals=int(y.sum()),**{k:m[k] for k in
                             ("roc_auc","average_precision","precision_at_10pct","recall_at_10pct")}))
    folds=pd.DataFrame(rows)
    cols=["roc_auc","average_precision","precision_at_10pct","recall_at_10pct"]
    term=folds.groupby(["protocol","term","model"],as_index=False).agg(
        folds=("heldout","size"),registrations=("registrations","sum"),withdrawals=("withdrawals","sum"),
        **{x:(x,"mean") for x in cols})
    sensitivity=[]
    for protocol,df in folds.groupby("protocol"):
        for module in sorted(df.module.unique()):
            p=df.loc[df.module.ne(module)].groupby("model")[cols].mean()
            sensitivity.append(dict(protocol=protocol,omitted_module=module,
                lightgbm_auc_gain=p.loc[MODELS[0],"roc_auc"]-p.loc[MODELS[1],"roc_auc"],
                lightgbm_recall_gain=p.loc[MODELS[0],"recall_at_10pct"]-p.loc[MODELS[1],"recall_at_10pct"]))
    out.mkdir(parents=True,exist_ok=True)
    folds.to_csv(out/"day42_per_presentation.csv",index=False)
    term.to_csv(out/"day42_by_term.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(out/"day42_omit_target_module.csv",index=False)
    print(term.round(4).to_string(index=False))
    print(pd.DataFrame(sensitivity).groupby("protocol")[["lightgbm_auc_gain","lightgbm_recall_gain"]].agg(["min","max"]).round(4))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))

