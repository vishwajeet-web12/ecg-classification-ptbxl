import os
import sys
import time
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score, average_precision_score
from model import Net

sets = {"I": [0], "II": [1], "I_II": [0, 1], "limb6": [0, 1, 2, 3, 4, 5], "lead8": [0, 1, 6, 7, 8, 9, 10, 11]}
name = sys.argv[1]
if name not in sets:
    print("unknown set", name, list(sets.keys()))
    sys.exit()
lid = sets[name]

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, "leads", lid)
os.makedirs("models", exist_ok=True)

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
X = np.load("data/X100.npy")[:, :, lid]
fold = meta["strat_fold"].values
Y = meta[classes].values.astype("float32")

tr = fold <= 8
va = fold == 9
te = fold == 10
itr = np.where(tr)[0]
iva = np.where(va)[0]
ite = np.where(te)[0]

mu = X[tr].mean(axis=(0, 1))
sd = X[tr].std(axis=(0, 1))
X = np.clip((X - mu) / sd, -10, 10)
X = torch.tensor(X.transpose(0, 2, 1).copy(), dtype=torch.float32, device=dev)
Yt = torch.tensor(Y, device=dev)


def aug(x):
    n = x.shape[0]
    s = torch.empty(n, 1, 1, device=dev).uniform_(0.9, 1.1)
    x = x * s + 0.03 * torch.randn_like(x)
    sh = int(np.random.randint(-50, 51))
    return torch.roll(x, sh, dims=2)


def predict(idx):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            b = torch.tensor(idx[i:i + 256], device=dev)
            with torch.autocast(dev, enabled=(dev == "cuda")):
                o = net(X[b])
            out.append(torch.sigmoid(o.float()).cpu().numpy())
    return np.concatenate(out)


net = Net(len(lid)).to(dev)
E = 30
bs = 128
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
steps = E * int(np.ceil(len(itr) / bs))
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

best = -1
for ep in range(E):
    net.train()
    t0 = time.time()
    perm = np.random.permutation(itr)
    tl = 0
    for i in range(0, len(perm), bs):
        b = torch.tensor(perm[i:i + bs], device=dev)
        x = aug(X[b])
        y = Yt[b]
        with torch.autocast(dev, enabled=(dev == "cuda")):
            o = net(x)
        loss = Fn.binary_cross_entropy_with_logits(o.float(), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sch.step()
        tl += loss.item() * len(b)
    pv = predict(iva)
    v = np.mean([roc_auc_score(Y[iva, j], pv[:, j]) for j in range(5)])
    print(ep + 1, "loss", round(tl / len(itr), 4), "val macro AUROC", round(v, 4), "sec", round(time.time() - t0))
    if v > best:
        best = v
        torch.save(net.state_dict(), "models/resnet1d_" + name + ".pt")

net.load_state_dict(torch.load("models/resnet1d_" + name + ".pt", map_location=dev))
pv = predict(iva)
pt = predict(ite)
a = [roc_auc_score(Y[ite, j], pt[:, j]) for j in range(5)]
p = [average_precision_score(Y[ite, j], pt[:, j]) for j in range(5)]
print("cnn", name)
print("  test AUROC", [round(x, 3) for x in a], "macro", round(np.mean(a), 3))
print("  test AUPRC", [round(x, 3) for x in p], "macro", round(np.mean(p), 3))
print("  best val macro AUROC", round(best, 3))
np.save("data/pred_cnn_" + name + "_val.npy", pv)
np.save("data/pred_cnn_" + name + "_test.npy", pt)

D = "/content/drive/MyDrive/ecg_data"
if os.path.exists(D):
    shutil.copy("data/pred_cnn_" + name + "_val.npy", D)
    shutil.copy("data/pred_cnn_" + name + "_test.npy", D)
    shutil.copy("models/resnet1d_" + name + ".pt", D)
    print("saved to drive")
print("done")