
"""Paired student-weight intervals for factorial AUROC main effects."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from forward_intervals import weighted_auc
from run_baselines import LABEL, hazard
from run_factorial import EVENTUAL, SCORES, attach_scores, split_indices
from run_mlp import mlp
from run_mlp_factorial import development_split

FACTORS = ("target", "split", "grouped", "with_scores")
LEVELS = (("eventual", "prospective"), ("random", "domain"), (False, True), (False, True))

def run(raw, features, out, n_seeds, replicates, architecture):
    base = load_cohort(raw)
    students = base.id_student.to_numpy()
    ids = np.unique(students)
    base[EVENTUAL] = base.final_result.eq("Withdrawn").astype(int)
    data = pd.read_csv(features)
    primary = [c for c in data if c not in KEY + [LABEL]]
    data = attach_scores(raw, data).merge(
        base[KEY + [EVENTUAL]].assign(idx=np.arange(len(base))), on=KEY, validate="many_to_one",
    )
    data["cluster"] = np.searchsorted(ids, data.id_student)
    rng = np.random.default_rng(2026)
    weights = rng.exponential(size=(replicates+1,len(ids)))
    weights[0] = 1
    cells = {}
    for seed, protocol, grouped in product(SEEDS[:n_seeds], *LEVELS[1:3]):
        sums = {(target,score,day):np.zeros(replicates+1) for target,score,day in product(LEVELS[0],LEVELS[3],LANDMARKS)}
        counts = dict.fromkeys(sums, 0)
        for _, source, test, _ in split_indices(base, protocol, grouped, seed):
            if architecture == "mlp":
                fit, val = development_split(source, students, grouped, seed)
                valid = data.loc[data.idx.isin(val)]
            else:
                fit = source
            training = data.loc[data.idx.isin(fit)]
            testing = data.loc[data.idx.isin(test)]
            for target, use_scores in product(LEVELS[0],LEVELS[3]):
                label = EVENTUAL if target=="eventual" else LABEL
                cols = primary + SCORES if use_scores else primary
                train = training.assign(**{LABEL:training[label]})
                if architecture == "mlp":
                    early = valid.assign(**{LABEL:valid[label]})
                    p, _, _ = mlp(train,early,testing,cols,seed,batch_size=2048,max_epochs=10)
                else:
                    p = hazard(train,testing,cols)
                for day, pos in testing.groupby("landmark").indices.items():
                    frame = testing.iloc[pos]
                    y = frame[label].to_numpy()
                    if y.min()==y.max():
                        continue
                    key = (target,use_scores,day)
                    ix = frame.cluster.to_numpy()
                    vals = [weighted_auc(p[pos],y,weights[start:start+16,ix]) for start in range(0,len(weights),16)]
                    sums[key] += np.concatenate(vals)
                    counts[key] += 1
        for (target,use_scores,day), values in sums.items():
            if not counts[target,use_scores,day]:
                raise ValueError("Factorial cell has no evaluable domains")
            cells[seed,day,target,protocol,grouped,use_scores] = values/counts[target,use_scores,day]
        print(architecture,seed,protocol,grouped,flush=True)
    results=[]
    for axis, name in enumerate(FACTORS):
        for day in LANDMARKS:
            high, low = [], []
            for (seed, landmark, *condition), values in cells.items():
                if day != landmark or condition[axis]!=LEVELS[axis][1]:
                    continue
                high.append(values)
                condition[axis]=LEVELS[axis][0]
                low.append(cells[seed,day,*condition])
            delta=(np.asarray(high)-np.asarray(low)).mean(axis=0)
            lo,hi=np.quantile(delta[1:],[.025,.975])
            results.append(dict(model=architecture,factor=name,landmark=day,seeds=n_seeds,
                                replicates=replicates,estimate=delta[0],lower_95=lo,upper_95=hi))
    pd.DataFrame(results).to_csv(out,index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","features","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--n-seeds",type=int,choices=range(1,len(SEEDS)+1),default=len(SEEDS))
    p.add_argument("--replicates",type=int,default=500)
    p.add_argument("--architecture",choices=("logistic","mlp"),required=True)
    run(**vars(p.parse_args()))

