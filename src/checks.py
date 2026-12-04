import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
raw = pd.read_csv("data/raw/ptb-xl/1.0.3/ptbxl_database.csv", index_col="ecg_id")
raw = raw.loc[meta.index]
X = np.load("data/X100.npy")

print(X.shape, len(meta))

sd = X.std(axis=1)
flat = (sd < 0.001).any(axis=1)
print("records with a flat lead", int(flat.sum()))
mx = np.abs(X).max(axis=(1, 2))
print("max amplitude percentiles 50/90/99/99.9", np.percentile(mx, [50, 90, 99, 99.9]).round(2))
print("records above 10 mV", int((mx > 10).sum()))

print("validated by human, share per fold")
print(meta.groupby("strat_fold")["validated_by_human"].mean().round(2))

cols = ["static_noise", "burst_noise", "baseline_drift", "electrodes_problems", "extra_beats", "pacemaker"]
for c in cols:
    f = raw[c].notna()
    a = f[meta["strat_fold"] <= 8].mean()
    b = f[meta["strat_fold"] >= 9].mean()
    print(c, "all", round(f.mean(), 3), "folds 1-8", round(a, 3), "folds 9-10", round(b, 3))

print("class share per fold")
print(meta.groupby("strat_fold")[classes].mean().round(3))

m = meta[classes].values
print("co-occurrence counts")
print(pd.DataFrame(m.T @ m, index=classes, columns=classes))

meta["ageg"] = pd.cut(meta["age"].clip(upper=90), [0, 40, 65, 91], right=False)
print("class share by age group")
print(meta.groupby("ageg", observed=True)[classes].mean().round(3))
print(meta["ageg"].value_counts().sort_index())
print("class share by sex (0 and 1 as coded in the file)")
print(meta.groupby("sex")[classes].mean().round(3))
print(meta["sex"].value_counts().to_dict())

rng = np.random.default_rng(1)
fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
for a, c in zip(ax, classes):
    ok = np.where((meta[c].values == 1) & (m.sum(axis=1) == 1))[0]
    j = rng.choice(ok)
    a.plot(X[j, :, 1])
    a.set_ylabel(c)
plt.savefig("figs/class_examples.png", dpi=120)
print("done")