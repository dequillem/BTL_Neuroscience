"""
common.py - phan dung chung cho 3 mo hinh phan loai (Logistic Regression, Random Forest, MLP).

Bai toan: du doan "benh nhan MCI co chuyen sang Alzheimer trong vong H thang hay khong" (H = 12/24/36).

Gan nhan tu cot time (thang) va event (1 = chuyen sang AD, 0 = censored):
    nhan 1 : event = 1 va time <= H
    nhan 0 : khong chuyen doi va con duoc theo doi it nhat H thang (time >= H)
    LOAI   : event = 0 va time < H  (het theo doi truoc moc H -> khong biet ket cuc;
             gan nhan 0 se sai nen loai khoi tap train/val/test)

Chia du lieu (60/20/20, theo benh nhan) lam TRUOC khi loai, theo dung cach chia cua phan DeepSurv
(phan tang theo event, cung seed) -> cung benh nhan nam o cung tap, so sanh cong bang.
Neu file co cot "split" (train/val/test) thi dung luon cot do.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from datasets import DEFAULTS, choose, list_datasets
from synthetic_data import TIERS, make_synthetic_adni

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


# ----------------------------------------------------------------------------- tham so
def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--data", default=None,
                    help="ten file trong thu muc data/ (khong can .csv) hoac 'synthetic'. Bo trong = hien menu")
    ap.add_argument("--data-dir", default=None,
                    help="thu muc chua cac file .csv (mac dinh: ./data, ../data hoac bien moi truong DEEPSURV_DATA_DIR)")
    ap.add_argument("--list", action="store_true", help="liet ke cac bo du lieu roi thoat")
    ap.add_argument("--horizon", type=int, nargs="+", default=[24],
                    help="moc H (thang). Mac dinh 24. Vi du: --horizon 12 24 36")
    ap.add_argument("--tier", default=None, choices=list(TIERS), help="nhom dac trung (thang 'features' trong json)")
    ap.add_argument("--time-col", default=None)
    ap.add_argument("--event-col", default=None)
    ap.add_argument("--patient-col", default=None)
    ap.add_argument("--seeds", type=int, default=3, help="so lan chia lai du lieu (bao cao mean +- sd)")
    ap.add_argument("--threshold", type=float, default=0.5, help="nguong xac suat de ra nhan 0/1")
    ap.add_argument("--n", type=int, default=800, help="so benh nhan gia lap")
    ap.add_argument("--out", default="results")
    return ap


# ----------------------------------------------------------------------------- du lieu
def load_cohort(args):
    """Tra ve (df voi cot time/event, danh sach cot dac trung, ten bo du lieu)."""
    if args.list:
        list_datasets(args.data_dir)
        raise SystemExit(0)
    name, conf = choose(args.data, args.data_dir)
    if conf is None:
        df = make_synthetic_adni(args.n, seed=0)
        print("[!] Dung DU LIEU GIA LAP - ket qua khong co y nghia lam sang.")
    else:
        tcol = args.time_col or conf["time_col"]
        ecol = args.event_col or conf["event_col"]
        args.patient_col = args.patient_col or conf["patient_col"]
        tier = args.tier or conf["tier"]
        print(f"Doc du lieu: {conf['path']}")
        df = pd.read_csv(conf["path"]).rename(columns={tcol: "time", ecol: "event"})
        for c in ("time", "event"):
            if c not in df.columns:
                raise SystemExit(f"Khong co cot '{c}' (dang tim '{tcol if c == 'time' else ecol}'). "
                                 f"Cac cot hien co: {list(df.columns)}")
    tier = (args.tier or (conf or {}).get("tier") or DEFAULTS["tier"])
    feats = (conf or {}).get("features")
    cols = list(feats) if feats and not args.tier else TIERS[tier]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"File thieu cot dac trung {missing}. Khai bao \"features\" trong datasets.json.")
    if args.patient_col and df[args.patient_col].duplicated().any():
        raise SystemExit("Co benh nhan xuat hien nhieu dong - can 1 dong / benh nhan (baseline).")
    df = df[df["time"] > 0].reset_index(drop=True)
    return df, cols, name


def make_split(df: pd.DataFrame, seed: int):
    if "split" in df.columns:
        s = df["split"].str.lower()
        return df[s == "train"], df[s.isin(["val", "valid", "validation"])], df[s == "test"]
    tr, rest = train_test_split(df, test_size=0.4, stratify=df["event"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["event"], random_state=seed)
    return tr, va, te


def add_label(d: pd.DataFrame, H: float) -> pd.DataFrame:
    pos = (d["event"] == 1) & (d["time"] <= H)
    neg = (d["time"] >= H) & ~pos
    out = d[pos | neg].copy()
    out["label"] = pos[pos | neg].astype(int).values
    return out


def preprocess(tr, va, te, cols):
    """Impute median + cot danh dau thieu + chuan hoa; FIT CHI TREN TRAIN (tranh ro ri)."""
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(tr[cols])
    sc = StandardScaler().fit(imp.transform(tr[cols]))
    f = lambda d: sc.transform(imp.transform(d[cols])).astype(np.float32)
    return f(tr), f(va), f(te)


# ----------------------------------------------------------------------------- danh gia
def evaluate(y, p, thr=0.5) -> dict:
    y = np.asarray(y)
    pred = (p >= thr).astype(int)
    both = len(np.unique(y)) == 2
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        roc_auc=roc_auc_score(y, p) if both else float("nan"),
        pr_auc=average_precision_score(y, p) if both else float("nan"),
    )


# ----------------------------------------------------------------------------- chay thi nghiem
def run(args, factories: dict, title: str = "classification"):
    """factories: {ten_mo_hinh: ham(seed) -> doi tuong co fit(X,y,Xv,yv) va predict_proba(X)}"""
    df, cols, name = load_cohort(args)
    os.makedirs(args.out, exist_ok=True)
    print(f"N={len(df)}, event={int(df.event.sum())} ({df.event.mean():.0%}), so dac trung goc={len(cols)}")

    rows, curves = [], {}
    for H in args.horizon:
        for seed in range(args.seeds):
            tr, va, te = make_split(df, seed)
            n_before = (len(tr), len(va), len(te))
            tr, va, te = (add_label(x, H) for x in (tr, va, te))
            if seed == 0:
                print(f"\n[H={H} thang] train/val/test: {len(tr)}/{len(va)}/{len(te)} benh nhan "
                      f"(loai {sum(n_before) - len(tr) - len(va) - len(te)} nguoi censored truoc moc H); "
                      f"ti le nhan 1: train {tr.label.mean():.0%}, test {te.label.mean():.0%}, "
                      f"so nhan 1 o test = {int(te.label.sum())}")
                if te.label.sum() < 20:
                    print("   [!] Tap test co rat it nhan 1 -> metric khong on dinh, can than khi dien giai.")
            Xtr, Xva, Xte = preprocess(tr, va, te, cols)
            for mname, factory in factories.items():
                model = factory(seed).fit(Xtr, tr.label.values, Xva, va.label.values)
                p = model.predict_proba(Xte)
                r = evaluate(te.label.values, p, args.threshold)
                r.update(model=mname, horizon=H, seed=seed, n_train=len(tr), n_test=len(te),
                         pos_rate_test=float(te.label.mean()))
                rows.append(r)
                if seed == 0:
                    curves[(H, mname)] = (te.label.values, p)

    res = pd.DataFrame(rows)
    first = ["model", "horizon", "seed", "n_train", "n_test", "pos_rate_test"] + METRICS
    res = res[first]
    summ = (res.groupby(["horizon", "model"], sort=False)[METRICS].agg(["mean", "std"]))
    summ.columns = [f"{a}_{'sd' if b == 'std' else 'mean'}" for a, b in summ.columns]
    summ = summ.reset_index()

    tag = "_".join(f"H{h}" for h in args.horizon)
    res.to_csv(os.path.join(args.out, f"{title}_per_seed_{tag}.csv"), index=False)
    xlsx = os.path.join(args.out, f"{title}_results.xlsx")
    pretty = summ[["horizon", "model"]].copy()
    for m in METRICS:
        pretty[m] = [f"{a:.3f} ± {0 if np.isnan(b) else b:.3f}" for a, b in zip(summ[f"{m}_mean"], summ[f"{m}_sd"])]
    with pd.ExcelWriter(xlsx) as w:
        pretty.to_excel(w, sheet_name="summary", index=False)
        summ.to_excel(w, sheet_name="summary_numeric", index=False)
        res.to_excel(w, sheet_name="per_seed", index=False)
    print("\n=== Ket qua tren tap TEST (mean ± sd qua cac lan chia) ===")
    print(pretty.to_string(index=False))
    print(f"\nDa luu: {xlsx}")
    _plots(curves, args)
    return res


def _plots(curves, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = os.path.join(args.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    for H in args.horizon:
        items = [(m, v) for (h, m), v in curves.items() if h == H]
        if not items:
            continue
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        for m, (y, p) in items:
            if len(np.unique(y)) == 2:
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y, p):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC - chuyen doi trong {H} thang")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"roc_H{H}.png"), dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(items), figsize=(3.4 * len(items), 3.4), squeeze=False)
        for ax, (m, (y, p)) in zip(axes[0], items):
            cm = confusion_matrix(y, (p >= args.threshold).astype(int), labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["0", "1"], yticklabels=["0", "1"],
                   xlabel="du doan", ylabel="thuc te", title=m)
        fig.suptitle(f"Confusion matrix, H={H} thang (nguong {args.threshold})", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"confusion_H{H}.png"), dpi=150)
        plt.close(fig)
    print(f"Hinh ve: {figdir}")
