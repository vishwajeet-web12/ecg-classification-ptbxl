import os
import numpy as np
import pandas as pd

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
X = np.load("data/X100.npy")
fold = meta["strat_fold"].values
Y = meta[classes].values
P = np.load("data/pred_cnn_test.npy")

ti = np.where(fold == 10)[0]
Yt = Y[ti]
rng = np.random.default_rng(4)

mu = X[fold <= 8].mean(axis=(0, 1))
sd = X[fold <= 8].std(axis=(0, 1))
os.makedirs("app_data", exist_ok=True)
np.savez("app_data/norm.npz", mu=mu, sd=sd)

names = ["Typical normal recording", "Labeled myocardial infarction", "Labeled ST/T change", "Labeled conduction disturbance", "Labeled hypertrophy"]
pick = []
titles = []
for j in range(5):
    ok = np.where((Yt[:, j] == 1) & (Yt.sum(axis=1) == 1) & (P[:, j] > 0.8))[0]
    if len(ok) == 0:
        ok = np.where((Yt[:, j] == 1) & (P[:, j] > 0.8))[0]
    pick.append(int(rng.choice(ok)))
    titles.append(names[j])

two = np.where((Yt.sum(axis=1) >= 2) & (((P > 0.6) & (Yt == 1)).sum(axis=1) >= 2))[0]
pick.append(int(rng.choice(two)))
titles.append("Two labeled findings")

r, c = np.where((Yt == 1) & (P < 0.2))
k = int(rng.integers(len(r)))
pick.append(int(r[k]))
titles.append("Where the model gets it wrong")
print("missed class", classes[c[k]], "score", round(float(P[r[k], c[k]]), 3))

idx = ti[pick]
np.savez_compressed("app_data/samples.npz", X=X[idx].astype("float32"), Y=Y[idx], scores=P[pick].astype("float32"), age=meta["age"].values[idx], title=np.array(titles), ecg_id=meta.index.values[idx])
print(titles)
print(P[pick].round(2))
print("done")