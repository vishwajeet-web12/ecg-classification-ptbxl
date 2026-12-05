import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score, average_precision_score

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev)
os.makedirs("models", exist_ok=True)

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
meta = pd.read_csv("data/meta.csv", index_col="ecg_id")
X = np.load("data/X100.npy")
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


class Block(nn.Module):
    def __init__(self, a, b, s):
        super().__init__()
        self.c1 = nn.Conv1d(a, b, 7, s, 3, bias=False)
        self.b1 = nn.BatchNorm1d(b)
        self.c2 = nn.Conv1d(b, b, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(b)
        self.dr = nn.Dropout(0.2)
        self.sk = None
        if a != b or s != 1:
            self.sk = nn.Sequential(nn.Conv1d(a, b, 1, s, bias=False), nn.BatchNorm1d(b))

    def forward(self, x):
        o = Fn.relu(self.b1(self.c1(x)))
        o = self.dr(o)
        o = self.b2(self.c2(o))
        if self.sk is not None:
            x = self.sk(x)
        return Fn.relu(o + x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, 64, 15, 1, 7, bias=False), nn.BatchNorm1d(64), nn.ReLU())
        cfg = [(64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 256, 2), (256, 256, 1)]
        self.blocks = nn.Sequential(*[Block(a, b, s) for a, b, s in cfg])
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 5))

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = torch.cat([x.mean(2), x.amax(2)], dim=1)
        return self.fc(x)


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


net = Net().to(dev)
print("params", sum(p.numel() for p in net.parameters()))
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
        torch.save(net.state_dict(), "models/resnet1d.pt")

net.load_state_dict(torch.load("models/resnet1d.pt", map_location=dev))
pv = predict(iva)
pt = predict(ite)
a = [roc_auc_score(Y[ite, j], pt[:, j]) for j in range(5)]
p = [average_precision_score(Y[ite, j], pt[:, j]) for j in range(5)]
print("cnn")
print("  test AUROC", [round(x, 3) for x in a], "macro", round(np.mean(a), 3))
print("  test AUPRC", [round(x, 3) for x in p], "macro", round(np.mean(p), 3))
print("  best val macro AUROC", round(best, 3))
np.save("data/pred_cnn_val.npy", pv)
np.save("data/pred_cnn_test.npy", pt)
print("done")