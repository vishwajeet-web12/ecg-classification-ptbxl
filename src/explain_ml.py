import json
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
F = np.load("data/F.npy")
names = json.load(open("data/feat_names.json"))
fold = meta["strat_fold"].values
Y = meta[classes].values
cols = list(range(2, F.shape[1]))
nm = [names[c] for c in cols]
tr = fold <= 8
va = fold == 9
te = fold == 10

imp = np.zeros((5, len(cols)))
for j in range(5):
    m = XGBClassifier(n_estimators=800, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, tree_method="hist", n_jobs=-1, eval_metric="auc", early_stopping_rounds=40)
    m.fit(F[tr][:, cols], Y[tr, j], eval_set=[(F[va][:, cols], Y[va, j])], verbose=False)
    k = m.best_iteration + 1
    m2 = XGBClassifier(n_estimators=k, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, tree_method="hist", n_jobs=-1)
    m2.fit(F[tr][:, cols], Y[tr, j])
    m2.save_model("models/xgb_" + classes[j] + ".json")
    sv = shap.TreeExplainer(m2).shap_values(F[te][:, cols])
    imp[j] = np.abs(sv).mean(axis=0)
    print(classes[j], "trees", k)


def grp(n):
    if n in ["hr", "sdnn", "rmssd", "nbeats"]:
        return "rhythm"
    if n.startswith("beat"):
        return "median beat"
    return "signal statistics"


g = np.array([grp(n) for n in nm])
for j in range(5):
    tot = imp[j].sum()
    print(classes[j], {k: round(imp[j][g == k].sum() / tot, 2) for k in ["rhythm", "signal statistics", "median beat"]})
    o = np.argsort(-imp[j])[:8]
    print("  top features", [(nm[i], round(imp[j][i], 3)) for i in o])

H = np.zeros((5, 12))
T = np.zeros((5, 20))
for i, n in enumerate(nm):
    if n.startswith("beat"):
        H[:, leads.index(n.split("_")[1])] += imp[:, i]
        T[:, int(n.split("_")[0][4:])] += imp[:, i]
H = H / H.sum(axis=1, keepdims=True)
T = T / T.sum(axis=1, keepdims=True)

for j in range(5):
    tl = np.argsort(-H[j])[:3]
    tt = np.argsort(-T[j])[:3]
    print(classes[j], "top leads in the median beat", [(leads[i], round(H[j][i], 2)) for i in tl])
    print("  top time bins (seconds from beat position)", [(round(-0.2 + 0.03 * t, 2), round(T[j][t], 2)) for t in tt])

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.imshow(H, cmap="Blues")
ax.set_xticks(range(12))
ax.set_xticklabels(leads)
ax.set_yticks(range(5))
ax.set_yticklabels(classes)
for a in range(5):
    for b in range(12):
        ax.text(b, a, int(round(H[a, b] * 100)), ha="center", va="center", fontsize=8)
ax.set_title("Share of median-beat SHAP importance by lead (%)")
plt.tight_layout()
plt.savefig("figs/shap_leads.png", dpi=150)
print("done")