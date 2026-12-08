"""Student-disjoint outer folds and grouped source partitions."""
import numpy as np
from math import ceil

def folds(base, protocol):
    student = base.id_student.to_numpy()
    module = base.code_module.astype(str)
    period = base.code_presentation.astype(str)
    # OULAD B starts in February; J starts in October.
    order = period.str[:4].astype(int)*2 + period.str[-1].map({'B':0,'J':1})
    if order.isna().any(): raise ValueError('Unknown presentation')
    domain = module if protocol == 'module' else module+'_'+period
    if protocol not in ('module','presentation','forward_sibling','forward_new_module'): raise ValueError(protocol)
    for held in sorted(domain.unique()):
        test = np.flatnonzero(domain.eq(held))
        eligible = ~domain.eq(held)
        if protocol.startswith('forward'):
            # Conservative: earlier year only, avoiding overlapping courses and unavailable outcomes.
            eligible &= period.str[:4].astype(int) < int(period.iloc[test[0]][:4])
            same = module.eq(module.iloc[test[0]])
            if protocol == 'forward_sibling' and not (eligible & same).any(): continue
            if protocol == 'forward_new_module': eligible &= ~same
        source = np.flatnonzero(eligible & ~np.isin(student, student[test]))
        if len(source):
            assert not set(student[source]) & set(student[test])
            yield held, source, test

def partitions(base, source, seed=42):
    groups = base.id_student.to_numpy()
    def split(idx, fraction, seed):
        unique_groups, group_index = np.unique(groups[idx], return_inverse=True)
        test_size = ceil(fraction * len(unique_groups))
        if test_size >= len(unique_groups):
            raise ValueError("Too few students for the requested source partitions")
        shuffled = np.random.RandomState(seed).permutation(len(unique_groups))
        in_test = np.isin(group_index, shuffled[:test_size])
        return idx[~in_test], idx[in_test]
    fit, rest = split(source,.4,seed)
    early, rest = split(rest,.75,seed+1)
    prob, conf = split(rest,2/3,seed+2)
    conf, policy = split(conf,.5,seed+3)
    parts = [fit,early,prob,conf,policy]
    for i,a in enumerate(parts):
        for b in parts[i+1:]: assert not set(groups[a]) & set(groups[b])
    return dict(zip(['fit','early_stop','probability_calibration','conformal','policy'],parts))

