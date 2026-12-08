
"""Compare three fixed Day 42 rankings on identical forward rows."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from run_baselines import metrics
from alert_budget_intervals import prepare, draw_alerts, BUDGETS
from audit_oulad import KEY
from run_baselines import LABEL

MODELS = ["lightgbm_hazard", "logistic_hazard", "recency"]

def run(folder, output):
    keys = ["protocol", "heldout", "landmark", "seed"] + KEY + [LABEL]
    filecols = [("predictions", MODELS[1:] + ["source_prevalence"]), ("boosted_predictions", MODELS[:1])]
    parts = []
    for name, cols in filecols:
        df = pd.read_csv(folder/f"{name}.csv.gz", usecols=keys+cols)
        parts.append(df.loc[df.protocol.str.startswith("forward_") & df.landmark.eq(42)])
    joined = parts[0].merge(parts[1], on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all() or joined[MODELS].isna().any().any():
        raise ValueError("Prediction cohorts do not match")
    joined = joined.drop(columns="_merge").groupby([k for k in keys if k!="seed"], as_index=False).mean()
    rng = np.random.default_rng(2026)
    rows, summary = [], []
    for protocol, frame in joined.groupby("protocol"):
        ids, inverse = np.unique(frame.id_student, return_inverse=True)
        domains, scores = [], []
        for pos in frame.groupby("heldout").indices.values():
            fold = frame.iloc[pos]
            y = fold[LABEL].to_numpy()
            domains.append([prepare(fold[m].to_numpy(), y, inverse[pos]) for m in MODELS])
            ref = np.mean((y-fold.source_prevalence.to_numpy())**2)
            for model in MODELS:
                p = fold[model].to_numpy()
                metric = metrics(y,p,False,0.5)
                auc, ap = metric["roc_auc"], metric["average_precision"] if np.unique(y).size==2 else np.nan
                bs = np.mean((y-p)**2) if model!="recency" else np.nan
                scores.append(dict(model=model,auroc=auc,average_precision=ap,brier=bs,brier_skill=1-bs/ref if ref else np.nan))
        for model, row in pd.DataFrame(scores).groupby("model").mean().iterrows():
            summary.append(dict(protocol=protocol,model=model,folds=len(domains),**row.to_dict()))
        batches = []
        for start in range(0,1001,25):
            w = rng.exponential(size=(min(25,1001-start),len(ids)))
            if start==0: w[0]=1
            batches.append(np.nanmean([np.stack([draw_alerts(p,w) for p in f],axis=1) for f in domains],axis=0))
        estimates=np.concatenate(batches)
        features=[(m,estimates[:,i]) for i,m in enumerate(MODELS)]
        features.extend((f"{MODELS[i]}_minus_{MODELS[j]}",estimates[:,i]-estimates[:,j]) for i,j in combinations(range(3),2))
        for name, values in features:
            for j,budget in enumerate(BUDGETS):
                for k,metric in enumerate(("precision","recall","events_captured")):
                    x=values[:,j,k]
                    lo,hi=np.quantile(x[1:],[.025,.975])
                    rows.append(dict(protocol=protocol,model=name,budget_pct=budget,metric=metric,estimate=x[0],lower_95=lo,upper_95=hi))
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/"matched_day42_budget.csv",index=False)
    pd.DataFrame(summary).to_csv(output/"matched_day42_primary.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))


