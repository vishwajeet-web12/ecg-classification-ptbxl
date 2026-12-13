import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
te = (meta["strat_fold"] == 10).values
Y = meta.loc[te, classes].values
pid = meta.loc[te, "patient_id"].values

names = ["agesex", "lr", "xgb_ecg", "xgb", "cnn", "cnn_lead8", "cnn_limb6", "cnn_II", "cnn_I"]
P = {}
for n in names:
    P[n] = np.load("data/pred_" + n + "_test.npy")
    print(n, P[n].shape)
P["cnn+xgb_ecg"] = (P["cnn"] + P["xgb_ecg"]) / 2
names = list(P.keys())

u, inv = np.unique(pid, return_inverse=True)
groups = [np.where(inv == k)[0] for k in range(len(u))]
print("test records", len(Y), "test patients", len(u))

rng = np.random.default_rng(0)
R = 1000
auc = {n: np.zeros((R, 5)) for n in names}
ap = {n: np.zeros((R, 5)) for n in names}
for r in range(R):
    pick = rng.integers(0, len(u), len(u))
    idx = np.concatenate([groups[k] for k in pick])
    for n in names:
        for j in range(5):
            auc[n][r, j] = roc_auc_score(Y[idx, j], P[n][idx, j])
            ap[n][r, j] = average_precision_score(Y[idx, j], P[n][idx, j])
    if (r + 1) % 100 == 0:
        print("bootstrap", r + 1)


def ci(v):
    return str(round(np.percentile(v, 2.5), 3)) + " to " + str(round(np.percentile(v, 97.5), 3))


rows = []
for n in names:
    a0 = [roc_auc_score(Y[:, j], P[n][:, j]) for j in range(5)]
    p0 = [average_precision_score(Y[:, j], P[n][:, j]) for j in range(5)]
    rows.append([n, round(np.mean(a0), 3), ci(auc[n].mean(axis=1)), round(np.mean(p0), 3), ci(ap[n].mean(axis=1))] + [round(x, 3) for x in a0])

t = pd.DataFrame(rows, columns=["model", "macro AUROC", "AUROC 95% CI", "macro AUPRC", "AUPRC 95% CI"] + classes)
print(t.to_string(index=False))
t.to_csv("figs/results.csv", index=False)


def diff(a, b):
    d = auc[a].mean(axis=1) - auc[b].mean(axis=1)
    e = ap[a].mean(axis=1) - ap[b].mean(axis=1)
    print(a, "minus", b, "| AUROC diff", ci(d), "| AUPRC diff", ci(e))


pairs = [("xgb_ecg", "agesex"), ("cnn", "xgb_ecg"), ("cnn", "lr"), ("cnn+xgb_ecg", "cnn"), ("cnn_lead8", "cnn"), ("cnn_limb6", "cnn_lead8"), ("cnn_II", "cnn_I"), ("cnn_limb6", "cnn_II"), ("cnn_I", "agesex"), ("cnn_lead8", "xgb_ecg")]
for a, b in pairs:
    diff(a, b)
print("done")