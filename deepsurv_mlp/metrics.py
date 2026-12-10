"""
metrics.py - cac thuoc do cho phan tich song con (chi dung numpy).

- concordance_index : C-index Harrell
- kaplan_meier      : duong Kaplan-Meier (cung dung de uoc luong phan phoi kiem duyet);
                      step_eval(...) doc gia tri cua ham bac thang tai thoi diem bat ky
- brier_score       : Brier co trong so IPCW tai mot moc thoi gian
- integrated_brier  : Brier tich hop tren mot luoi thoi gian
"""
from __future__ import annotations

import numpy as np


def concordance_index(time, event, risk) -> float:
    """C-index Harrell.

    Cap (i, j) so sanh duoc neu i co su kien va time_i < time_j.
    Dung (concordant) neu risk_i > risk_j; hoa diem risk bang nhau tinh 0.5.
    Cap trung thoi gian khong duoc tinh (co the lech nhe so voi thu vien khac).
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, dtype=float)
    comparable = (time[:, None] < time[None, :]) & event[:, None]
    n_comp = comparable.sum()
    if n_comp == 0:
        return float("nan")
    conc = ((risk[:, None] > risk[None, :]) & comparable).sum()
    tied = ((risk[:, None] == risk[None, :]) & comparable).sum()
    return float((conc + 0.5 * tied) / n_comp)


def kaplan_meier(time, event):
    """Tra ve (times, surv) voi times[0]=0, surv[0]=1. Ham bac thang phai-lien-tuc."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    ev_times = np.unique(time[event == 1])
    surv, s = [1.0], 1.0
    for t in ev_times:
        at_risk = (time >= t).sum()
        d = ((time == t) & (event == 1)).sum()
        s *= 1.0 - d / at_risk
        surv.append(s)
    return np.concatenate([[0.0], ev_times]), np.array(surv)


def step_eval(times, values, t):
    """Gia tri cua ham bac thang (phai-lien-tuc) tai t (co the la mang)."""
    idx = np.searchsorted(times, np.asarray(t, dtype=float), side="right") - 1
    return values[np.clip(idx, 0, None)]


def brier_score(time_train, event_train, time_test, event_test, surv_prob, t, eps=1e-3) -> float:
    """Brier co trong so IPCW (Graf) tai thoi diem t.

    surv_prob: (n_test,) = S(t | x_i) du doan.
    Phan phoi kiem duyet G duoc uoc luong bang KM tren tap TRAIN.
    """
    time_test = np.asarray(time_test, dtype=float)
    event_test = np.asarray(event_test).astype(bool)
    surv_prob = np.asarray(surv_prob, dtype=float)
    ct, cs = kaplan_meier(time_train, 1 - np.asarray(event_train).astype(int))
    died = event_test & (time_test <= t)
    alive = time_test > t
    g_t = max(float(step_eval(ct, cs, t)), eps)
    g_i = np.maximum(step_eval(ct, cs, time_test), eps)
    term = np.zeros_like(surv_prob)
    term[died] = (surv_prob[died] ** 2) / g_i[died]
    term[alive] = ((1.0 - surv_prob[alive]) ** 2) / g_t
    return float(term.mean())


def integrated_brier(time_train, event_train, time_test, event_test, surv_matrix, grid) -> float:
    """Brier tich hop tren `grid` (tang dan). surv_matrix: (n_test, len(grid))."""
    grid = np.asarray(grid, dtype=float)
    bs = np.array([
        brier_score(time_train, event_train, time_test, event_test, surv_matrix[:, k], t)
        for k, t in enumerate(grid)
    ])
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


def binary_auc_at_horizon(time, event, score, horizon):
    """ROC-AUC cua bai toan 'chuyen doi AD trong vong `horizon` thang' tren cung quy tac nhan voi ml_classification.

    duong: event == 1 va time <= horizon; am: time >= horizon va khong phai duong;
    bo qua: bi censor truoc `horizon`. Tra ve (auc, n_dung, n_duong, n_am); auc = NaN neu thieu mot lop.
    """
    from sklearn.metrics import roc_auc_score
    time, event, score = (np.asarray(a) for a in (time, event, score))
    pos = (event == 1) & (time <= horizon)
    neg = (time >= horizon) & ~pos
    keep = pos | neg
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan"), int(keep.sum()), int(pos.sum()), int(neg.sum())
    return float(roc_auc_score(pos[keep].astype(int), score[keep])), int(keep.sum()), int(pos.sum()), int(neg.sum())
