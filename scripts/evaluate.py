"""Score VLM yes/no answers against ACDC labels (MINF vs NOR) and against the cine-derived
quantitative baseline (EF, minimum segmental thickening). Writes outputs/results/table.csv and .tex."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

out = Path("outputs/results"); out.mkdir(parents=True, exist_ok=True)
rows = []

# Quantitative cine baselines (label-free thresholds, no training)
m = pd.read_csv("outputs/cine/metrics.csv")
m = m[m.group.isin(["MINF", "NOR"])]
y = (m.group == "MINF").astype(int).values
for name, score, thr in [("Cine baseline: EF<45%", -m.EF.values, -45),
                         ("Cine baseline: min thickening<0.15", -m.min_thickening.values, -0.15)]:
    pred = (score > thr).astype(int)
    rows.append(dict(method=name, n=len(y), unparsable=0,
                     bal_acc=balanced_accuracy_score(y, pred), f1=f1_score(y, pred),
                     auroc=roc_auc_score(y, score)))

f = Path("outputs/vlm/responses.jsonl")
if f.exists():
    r = pd.DataFrame(map(json.loads, f.open()))
    r = r[r.task == "yesno"]
    for mode, g in r.groupby("mode"):
        ok = g[g.pred >= 0]
        rows.append(dict(method=f"NV-Reason-CT zero-shot ({mode})", n=len(g),
                         unparsable=int((g.pred < 0).sum()),
                         bal_acc=balanced_accuracy_score(ok.label, ok.pred) if len(ok) else np.nan,
                         f1=f1_score(ok.label, ok.pred) if len(ok) else np.nan,
                         auroc=np.nan, yes_rate=ok.pred.mean() if len(ok) else np.nan))

t = pd.DataFrame(rows)
t.to_csv(out / "table.csv", index=False)
t.to_latex(out / "table.tex", index=False, float_format="%.3f", na_rep="--")
print(t.to_string(index=False))
