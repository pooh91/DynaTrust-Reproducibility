"""Compare causal LSTM, GRU and temporal convolution hazard models."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, metrics
from splits import partitions

MODELS = ("lstm_hazard", "gru_hazard", "tcn_hazard")
FOLD = ["protocol", "heldout", "seed", "landmark"]


class SequenceHazard(nn.Module):
    def __init__(self, name, inputs, hidden=16):
        super().__init__()
        self.name = name
        if name == "tcn_hazard":
            self.encoder = nn.ModuleList([
                nn.Conv1d(inputs, hidden, kernel_size=3),
                nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2),
            ])
        else:
            recurrent = {"lstm_hazard": nn.LSTM, "gru_hazard": nn.GRU}[name]
            self.encoder = recurrent(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        if self.name == "tcn_hazard":
            h = x.transpose(1, 2)
            for left, layer in zip((2, 4), self.encoder):
                h = F.relu(layer(F.pad(h, (left, 0))))
            h = h.transpose(1, 2)
        else:
            h, _ = self.encoder(x)
        return self.head(h).squeeze(-1)


def sequence_data(data, columns, size):
    registration = data.registration_index.to_numpy()
    time = data.landmark.map({day: index for index, day in enumerate(LANDMARKS)}).to_numpy()
    x = np.zeros((size, len(LANDMARKS), len(columns)), dtype=np.float32)
    y = np.zeros((size, len(LANDMARKS)), dtype=np.float32)
    active = np.zeros_like(y, dtype=bool)
    x[registration, time] = data[columns].to_numpy(np.float32)
    y[registration, time] = data[LABEL].to_numpy(np.float32)
    active[registration, time] = True
    return x, y, active


def tensors(x, y, active, indices, mean, scale):
    mask = active[indices]
    normalized = np.where(mask[:, :, None], (x[indices] - mean) / scale, 0)
    values = np.concatenate((normalized, mask[:, :, None]), axis=2)
    return torch.from_numpy(values), torch.from_numpy(y[indices]), torch.from_numpy(mask)


def train_model(name, fit, early, target, seed):
    torch.manual_seed(seed)
    model = SequenceHazard(name, fit[0].shape[-1])
    with torch.no_grad():
        prior = fit[1][fit[2]].mean()
        model.head.bias.fill_(torch.logit(prior))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    generator = torch.Generator().manual_seed(seed)
    best, best_loss, best_epoch = None, float("inf"), 0
    for epoch in range(1, 13):
        model.train()
        for batch in torch.randperm(len(fit[0]), generator=generator).split(512):
            mask = fit[2][batch]
            if not mask.any():
                continue
            logits = model(fit[0][batch])
            loss = F.binary_cross_entropy_with_logits(logits[mask], fit[1][batch][mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = F.binary_cross_entropy_with_logits(model(early[0])[early[2]], early[1][early[2]]).item()
        if loss < best_loss - 1e-6:
            best, best_loss, best_epoch = deepcopy(model.state_dict()), loss, epoch
        if epoch - best_epoch >= 3:
            break
    if best is None:
        raise RuntimeError("No finite validation loss")
    model.load_state_dict(best)
    with torch.no_grad():
        scores = torch.sigmoid(model(target[0])).numpy()
    return scores, best_epoch, best_loss


def run(raw, features, baseline_path, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    data = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))), on=KEY, validate="many_to_one")
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid landmark rows")
    x, y, active = sequence_data(data, columns, len(base))
    key = FOLD + KEY + [LABEL]
    baseline = pd.read_csv(baseline_path, usecols=key)
    baseline = baseline.loc[baseline.protocol.str.startswith("forward_")].reset_index(drop=True)
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    rows, predictions = [], []
    for protocol, domain, _, source, test in forward_folds(base, bounds, 30):
        if not len(source):
            continue
        protocol, held = f"forward_{protocol}", "_".join(domain)
        test_rows = data.loc[data.registration_index.isin(test)]
        local = np.full(len(base), -1, dtype=int)
        local[test] = np.arange(len(test))
        for seed in SEEDS:
            roles = partitions(base, source, seed)
            fit, early = roles["fit"], roles["early_stop"]
            groups = [set(base.id_student.iloc[idx]) for idx in (fit, early, test)]
            if groups[0] & groups[1] or (groups[0] | groups[1]) & groups[2]:
                raise ValueError("Sequence model source/test overlap")
            observed = x[fit][active[fit]]
            mean, scale = observed.mean(axis=0), observed.std(axis=0)
            scale[scale == 0] = 1
            fit_data, early_data, target = (
                tensors(x, y, active, idx, mean, scale) for idx in (fit, early, test)
            )
            scored = {name: train_model(name, fit_data, early_data, target, seed) for name in MODELS}
            for time, day in enumerate(LANDMARKS):
                current = test_rows.loc[test_rows.landmark.eq(day)]
                labels = current[LABEL].to_numpy()
                position = local[current.registration_index]
                if not np.all(active[test[position], time]) or np.any(position < 0):
                    raise ValueError("Target history alignment failed")
                prevalence = y[fit, time][active[fit, time]].mean(dtype=np.float64)
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                outputs = {}
                for name, (scores, epoch, loss) in scored.items():
                    p = scores[position, time]
                    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                        raise ValueError("Invalid sequence probability")
                    outputs[name] = p
                    rows.append(dict(**ident, model=name, at_risk=len(labels), events=int(labels.sum()),
                                     selected_epoch=epoch, source_validation_loss=loss,
                                     **metrics(labels, p, True, prevalence)))
                predictions.append(current[KEY + [LABEL]].assign(**ident, **outputs))
        print(f"Completed {protocol}/{held}", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    pd.testing.assert_frame_equal(pred[key], baseline[key])
    result = pd.DataFrame(rows)
    measures = ["roc_auc", "average_precision", "brier", "brier_skill",
                "precision_at_10pct", "recall_at_10pct", "lift_at_10pct"]
    index = ["protocol", "landmark", "model"]
    domain = result.groupby(index + ["heldout"])[measures].mean()
    groups = domain.groupby(level=[0, 1, 2])
    summary = groups.mean().assign(worst_domain_auc=groups.roc_auc.min(), domains_with_auc=groups.roc_auc.count())
    output.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output / "sequence_predictions.csv.gz", index=False)
    result.to_csv(output / "sequence_fold_metrics.csv", index=False)
    summary.to_csv(output / "sequence_macro_metrics.csv")
    print(f"Verified {len(pred):,} prediction rows")
    print(summary.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.baseline_predictions, args.output)

