"""
mlp_model.py - MLP (PyTorch) du doan "chuyen sang AD trong H thang" (phan loai nhi phan).

Mang:  x -> [Linear -> ReLU -> Dropout] x (so lop an) -> Linear(1) -> sigmoid -> xac suat chuyen doi
Moi so trong --hidden la 1 lop an (mac dinh 32 16 = 2 lop an); de trong = khong lop an (tuong duong hoi quy logistic).
Loss : binary cross-entropy co trong so lop (pos_weight = so nhan 0 / so nhan 1).
Train: Adam + weight decay, mini-batch 64, early stopping theo loss tren tap validation, lay trong so tot nhat.
Khac voi DeepSurv (phan survival): day la bai toan NHAN NHI PHAN theo moc H, khong dung time/event truc tiep
va khong co loss Cox.
"""
import argparse
import copy

import numpy as np
import torch
from torch import nn

from common import add_common_args, run


class MLPClassifier:
    def __init__(self, hidden=(32, 16), dropout=0.2, lr=1e-3, weight_decay=1e-3, batch_size=64,
                 max_epochs=300, patience=30, seed=0, device="cpu"):
        self.hidden, self.dropout, self.lr, self.weight_decay = tuple(hidden), dropout, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.seed, self.device = seed, device
        self.history_ = {"train_loss": [], "val_loss": []}

    def _build(self, d):
        layers = []
        for h in self.hidden:  # moi so trong `hidden` = 1 lop an
            layers += [nn.Linear(d, h), nn.ReLU()]
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            d = h
        layers.append(nn.Linear(d, 1))  # lop dau ra: 1 logit
        return nn.Sequential(*layers)

    def fit(self, X, y, Xv=None, yv=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        dev = self.device
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
        yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
        n_pos = float(yt.sum())
        pos_weight = torch.tensor((len(yt) - n_pos) / max(n_pos, 1.0), device=dev)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.net_ = self._build(Xt.shape[1]).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        has_val = Xv is not None and len(Xv) > 0
        if has_val:
            Xvt = torch.as_tensor(Xv, dtype=torch.float32, device=dev)
            yvt = torch.as_tensor(yv, dtype=torch.float32, device=dev)

        best, best_state, bad = np.inf, None, 0
        n = len(Xt)
        for epoch in range(self.max_epochs):
            self.net_.train()
            perm = torch.randperm(n, device=dev)
            losses = []
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = lossf(self.net_(Xt[idx]).squeeze(-1), yt[idx])
                loss.backward()
                opt.step()
                losses.append(loss.item())
            self.history_["train_loss"].append(float(np.mean(losses)))
            if not has_val:
                continue
            self.net_.eval()
            with torch.no_grad():
                vl = lossf(self.net_(Xvt).squeeze(-1), yvt).item()
            self.history_["val_loss"].append(vl)
            if vl < best - 1e-5:
                best, bad, best_state = vl, 0, copy.deepcopy(self.net_.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def predict_proba(self, X):
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        self.net_.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net_(Xt).squeeze(-1)).cpu().numpy().astype(np.float64)


NAME = "MLP"

if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--hidden", type=int, nargs="*", default=[32, 16],
                    help="so nut moi lop an, vi du --hidden 64 32 (de trong = khong lop an)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    a = ap.parse_args()
    run(a, {NAME: lambda s: MLPClassifier(a.hidden, a.dropout, a.lr, a.weight_decay, seed=s)}, title="mlp")
