import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
F = np.load("data/F.npy")
Y = meta[classes].values
fold = meta["strat_fold"].values
tr, va, te = fold <= 8, fold == 9, fold == 10
print("train", tr.sum(), "val", va.sum(), "test", te.sum())


def aucs(y, p):
    a = [roc_auc_score(y[:, k], p[:, k]) for k in range(5)]
    return a + [np.mean(a)]


def fit_lr(cols, c):
    pv = np.zeros((va.sum(), 5))
    pt = np.zeros((te.sum(), 5))
    for k in range(5):
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        m.fit(F[tr][:, cols], Y[tr, k])
        pv[:, k] = m.predict_proba(F[va][:, cols])[:, 1]
        pt[:, k] = m.predict_proba(F[te][:, cols])[:, 1]
    return pv, pt


rows = {}
preds = {}

pv, pt = fit_lr([0, 1], 1.0)
rows["age_sex_lr"] = (aucs(Y[va], pv), aucs(Y[te], pt))
preds["age_sex_lr"] = (pv, pt)
print("age+sex done")

allc = list(range(F.shape[1]))
best = None
for c in [0.01, 0.1, 1.0]:
    pv, pt = fit_lr(allc, c)
    v = aucs(Y[va], pv)[-1]
    print("lr C", c, "val macro AUROC", round(v, 4))
    if best is None or v > best[0]:
        best = (v, c, pv, pt)
print("chosen C", best[1])
rows["features_lr"] = (aucs(Y[va], best[2]), aucs(Y[te], best[3]))
preds["features_lr"] = (best[2], best[3])

pv = np.zeros((va.sum(), 5))
pt = np.zeros((te.sum(), 5))
for k in range(5):
    m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, tree_method="hist", eval_metric="auc", early_stopping_rounds=100)
    m.fit(F[tr], Y[tr, k], eval_set=[(F[va], Y[va, k])], verbose=False)
    print(classes[k], "best trees", m.best_iteration)
    pv[:, k] = m.predict_proba(F[va])[:, 1]
    pt[:, k] = m.predict_proba(F[te])[:, 1]
    m.save_model("models/xgb_" + classes[k] + ".json")
rows["features_xgb"] = (aucs(Y[va], pv), aucs(Y[te], pt))
preds["features_xgb"] = (pv, pt)

cols = classes + ["macro"]
print("\nVALIDATION AUROC (fold 9)")
print(pd.DataFrame({k: v[0] for k, v in rows.items()}, index=cols).T.round(3))
print("\nTEST AUROC (fold 10)")
print(pd.DataFrame({k: v[1] for k, v in rows.items()}, index=cols).T.round(3))

np.savez("data/preds_baselines.npz", **{k + "_val": v[0] for k, v in preds.items()}, **{k + "_test": v[1] for k, v in preds.items()})
print("done")