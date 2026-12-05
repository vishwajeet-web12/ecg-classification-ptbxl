import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from model import Net

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev)
torch.manual_seed(0)
rng = np.random.default_rng(0)

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
X = np.load("data/X100.npy")
fold = meta["strat_fold"].values
Y = meta[classes].values
tr = fold <= 8
te = fold == 10

mu = X[tr].mean(axis=(0, 1))
sd = X[tr].std(axis=(0, 1))
raw = X[te].copy()
Z = np.clip((raw - mu) / sd, -10, 10).transpose(0, 2, 1).astype("float32")
Yt = Y[te]
del X

net = Net().to(dev)
net.load_state_dict(torch.load("models/resnet1d.pt", map_location=dev))
net.eval()


def predict(Zn):
    out = []
    with torch.no_grad():
        for i in range(0, len(Zn), 256):
            b = torch.tensor(Zn[i:i + 256], device=dev)
            out.append(torch.sigmoid(net(b)).cpu().numpy())
    return np.concatenate(out)


def macro(p):
    return np.mean([roc_auc_score(Yt[:, j], p[:, j]) for j in range(5)])


base = predict(Z)
print("clean test macro AUROC", round(macro(base), 3))

print("gaussian noise, sigma in standardized units")
for s in [0.05, 0.1, 0.2, 0.4, 0.8]:
    Zn = Z + s * rng.standard_normal(Z.shape).astype("float32")
    print(" ", s, round(macro(predict(Zn)), 3))

t = np.arange(1000) / 100.0
print("baseline wander, 0.3 Hz sinusoid, amplitude in standardized units")
for a in [0.5, 1.0, 2.0]:
    ph = rng.uniform(0, 2 * np.pi, (len(Z), 1, 1))
    w = (a * np.sin(2 * np.pi * 0.3 * t[None, None, :] + ph)).astype("float32")
    print(" ", a, round(macro(predict(Z + w)), 3))

print("random leads set to zero, mean of 5 draws")
for k in [1, 2, 4, 6, 8]:
    r = []
    for d in range(5):
        Zn = Z.copy()
        drop = rng.choice(12, k, replace=False)
        Zn[:, drop, :] = 0
        r.append(macro(predict(Zn)))
    print(" ", k, round(np.mean(r), 3), "min", round(min(r), 3), "max", round(max(r), 3))

print("macro AUROC when one lead is zeroed")
for l in range(12):
    Zn = Z.copy()
    Zn[:, l, :] = 0
    print(" ", leads[l], round(macro(predict(Zn)), 3))


def cam(Zn, j):
    out = []
    for i in range(0, len(Zn), 128):
        b = torch.tensor(Zn[i:i + 128], device=dev)
        f = net.features(b).detach().requires_grad_(True)
        o = net.head(f)[:, j].sum()
        g = torch.autograd.grad(o, f)[0]
        w = g.mean(2, keepdim=True)
        c = Fn.relu((w * f).sum(1, keepdim=True))
        c = Fn.interpolate(c, size=1000, mode="linear", align_corners=False)[:, 0]
        c = c / (c.amax(1, keepdim=True) + 1e-8)
        out.append(c.detach().cpu().numpy())
    return np.concatenate(out)


print("deletion test: mean predicted probability for true positives")
k = 200
for j in range(5):
    idx = np.where(Yt[:, j] == 1)[0]
    c = cam(Z[idx], j)
    top = np.argsort(-c, axis=1)[:, :k]
    Zt = Z[idx].copy()
    Zr = Z[idx].copy()
    for r in range(len(idx)):
        Zt[r][:, top[r]] = 0
        Zr[r][:, rng.choice(1000, k, replace=False)] = 0
    p0 = predict(Z[idx])[:, j].mean()
    p1 = predict(Zt)[:, j].mean()
    p2 = predict(Zr)[:, j].mean()
    print(" ", classes[j], len(idx), "original", round(p0, 3), "salient 20% removed", round(p1, 3), "random 20% removed", round(p2, 3))

show = [1, 5, 11, 6, 10]
fig, ax = plt.subplots(5, 1, figsize=(10, 12))
for a, j, l in zip(ax, range(5), show):
    ok = np.where((Yt[:, j] == 1) & (Yt.sum(axis=1) == 1) & (base[:, j] > 0.8))[0]
    i = rng.choice(ok)
    c = cam(Z[i:i + 1], j)[0]
    sig = raw[i, :, l]
    lo = sig.min() - 0.2
    hi = sig.max() + 0.2
    a.imshow(c[None, :], aspect="auto", extent=[0, 10, lo, hi], cmap="Reds", alpha=0.6, vmin=0, vmax=1)
    a.plot(t, sig, color="k", lw=0.8)
    a.set_xlim(0, 10)
    a.set_ylim(lo, hi)
    a.set_title(classes[j] + " (true positive, predicted " + str(round(float(base[i, j]), 2)) + "), lead " + leads[l] + ", red = model attention")
plt.tight_layout()
plt.savefig("figs/gradcam_examples.png", dpi=130)
print("done")