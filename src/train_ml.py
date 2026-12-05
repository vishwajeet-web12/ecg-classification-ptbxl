import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
F = np.load("data/F.npy")
fold = meta["strat_fold"].values
Y = meta[classes].values

tr = fold <= 8
va = fold == 9
te = fold == 10
print("train", tr.sum(), "val", va.sum(), "test", te.sum())
print("test prevalence", Y[te].mean(axis=0).round(3))


def score(name, pv, pt):
    a = [roc_auc_score(Y[te, j], pt[:, j]) for j in range(5)]
    p = [average_precision_score(Y[te, j], pt[:, j]) for j in range(5)]
    v = [roc_auc_score(Y[va, j], pv[:, j]) for j in range(5)]
    print(name)
    print("  test AUROC", [round(x, 3) for x in a], "macro", round(np.mean(a), 3))
    print("  test AUPRC", [round(x, 3) for x in p], "macro", round(np.mean(p), 3))
    print("  val macro AUROC", round(np.mean(v), 3))
    np.save("data/pred_" + name + "_val.npy", pv)
    np.save("data/pred_" + name + "_test.npy", pt)


def run_xgb(cols, name, depth):
    pv = np.zeros((va.sum(), 5))
    pt = np.zeros((te.sum(), 5))
    for j in range(5):
        m = XGBClassifier(n_estimators=800, max_depth=depth, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, tree_method="hist", n_jobs=-1, eval_metric="auc", early_stopping_rounds=40)
        m.fit(F[tr][:, cols], Y[tr, j], eval_set=[(F[va][:, cols], Y[va, j])], verbose=False)
        r = (0, m.best_iteration + 1)
        pv[:, j] = m.predict_proba(F[va][:, cols], iteration_range=r)[:, 1]
        pt[:, j] = m.predict_proba(F[te][:, cols], iteration_range=r)[:, 1]
    score(name, pv, pt)


def run_lr(cols, name):
    pv = np.zeros((va.sum(), 5))
    pt = np.zeros((te.sum(), 5))
    for j in range(5):
        best = None
        for c in [0.01, 0.1, 1.0]:
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, max_iter=1000))
            m.fit(F[tr][:, cols], Y[tr, j])
            q = m.predict_proba(F[va][:, cols])[:, 1]
            s = roc_auc_score(Y[va, j], q)
            if best is None or s > best[0]:
                best = (s, m)
        m = best[1]
        pv[:, j] = m.predict_proba(F[va][:, cols])[:, 1]
        pt[:, j] = m.predict_proba(F[te][:, cols])[:, 1]
    score(name, pv, pt)


allc = list(range(F.shape[1]))
ecg = list(range(2, F.shape[1]))
run_xgb([0, 1], "agesex", 2)
run_xgb(ecg, "xgb_ecg", 4)
run_lr(allc, "lr")
run_xgb(allc, "xgb", 4)
print("done")