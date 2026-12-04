import json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
X = np.load("data/X100.npy")
n = len(X)


def stats(x):
    return np.concatenate([x.mean(1), x.std(1), x.min(1), x.max(1), np.percentile(x, 5, axis=1), np.percentile(x, 95, axis=1), np.abs(np.diff(x, axis=1)).mean(1)], axis=1)


S = np.concatenate([stats(X[i:i + 2000]) for i in range(0, n, 2000)])
print("stats", S.shape)

R = np.full((n, 4), np.nan, dtype="float32")
B = np.full((n, 240), np.nan, dtype="float32")

for i in range(n):
    x = X[i]
    d = np.diff(x[:, 1])
    s = np.convolve(d * d, np.ones(8) / 8, mode="same")
    if s.max() > 0:
        p, _ = find_peaks(s, height=0.4 * s.max(), distance=30)
        R[i, 3] = len(p)
        if len(p) >= 3:
            rr = np.diff(p) / 100.0
            R[i, 0] = 60.0 / rr.mean()
            R[i, 1] = rr.std() * 1000
            R[i, 2] = np.sqrt((np.diff(rr) ** 2).mean()) * 1000
        w = [x[q - 20:q + 40] for q in p if q >= 20 and q + 40 <= 1000]
        if len(w) >= 2:
            mb = np.median(np.stack(w), axis=0)
            mb = mb - mb[:5].mean(0)
            B[i] = mb.reshape(20, 3, 12).mean(1).reshape(-1)
    if (i + 1) % 3000 == 0:
        print("done", i + 1)

A = np.stack([meta["age"].clip(upper=90).values, meta["sex"].values], axis=1).astype("float32")
F = np.concatenate([A, R, S.astype("float32"), B], axis=1)
names = ["age", "sex", "hr", "sdnn", "rmssd", "nbeats"] + [s + "_" + l for s in ["mean", "std", "min", "max", "p5", "p95", "rough"] for l in leads] + ["beat" + str(t) + "_" + l for t in range(20) for l in leads]
print(F.shape, len(names))

np.save("data/F.npy", F)
json.dump(names, open("data/feat_names.json", "w"))

hr = R[:, 0]
print("records with fewer than 3 detected beats", int(np.isnan(hr).sum()))
print("heart rate percentiles 1/5/50/95/99", np.nanpercentile(hr, [1, 5, 50, 95, 99]).round(0))
print("detected beats percentiles 5/50/95", np.nanpercentile(R[:, 3], [5, 50, 95]))
print("records with no median beat", int(np.isnan(B[:, 0]).sum()))
print("done")