import torch
import torch.nn as nn
import torch.nn.functional as Fn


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
    def __init__(self, c=12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c, 64, 15, 1, 7, bias=False), nn.BatchNorm1d(64), nn.ReLU())
        cfg = [(64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 256, 2), (256, 256, 1)]
        self.blocks = nn.Sequential(*[Block(a, b, s) for a, b, s in cfg])
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 5))

    def features(self, x):
        return self.blocks(self.stem(x))

    def head(self, f):
        return self.fc(torch.cat([f.mean(2), f.amax(2)], dim=1))

    def forward(self, x):
        return self.head(self.features(x))