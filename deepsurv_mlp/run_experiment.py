"""
run_experiment.py - pipeline day du: chia du lieu -> tien xu ly -> huan luyen -> danh gia.

Chay thu voi du lieu gia lap:
    python run_experiment.py
Chay voi ADNI that (CHI CHAY CUC BO, khong dua du lieu len dich vu ben ngoai):
    python run_experiment.py --csv adni_baseline.csv --time-col time --event-col event \
        --tier "A+B+C" --patient-col RID

CSV that phai co 1 dong / benh nhan (chi dac trung tai baseline), cot thoi gian (thang)
va cot su kien (1 = chuyen doi sang AD, 0 = kiem duyet). Ten cot dac trung cua tung tier
sua trong TIERS (synthetic_data.py) cho khop file that.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import metrics as M
from deepsurv import DeepSurv
from preprocessing import SPLIT_NAMES, fixed_patient_split, make_preprocessor
from synthetic_data import TIERS, make_synthetic_adni

HORIZONS = (12, 24, 36)


def split(df, event_col, seed, patient_col=None):
    """60/20/20, phan tang theo su kien. Moi benh nhan chi 1 dong -> khong ro ri."""
    if patient_col is not None and df[patient_col].duplicated().any():
        raise ValueError("Co benh nhan xuat hien nhieu dong - phai gop ve 1 dong/benh nhan (baseline).")
    tr, rest = train_test_split(df, test_size=0.4, stratify=df[event_col], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest[event_col], random_state=seed)
    return tr, va, te


def preprocess(tr, va, te, cols):
    """Fit CHI tren train (tranh ro ri), them cot danh dau thieu."""
    preprocessor = make_preprocessor().fit(tr[cols])
    return tuple(preprocessor.transform(part[cols]).astype(np.float32) for part in (tr, va, te))


def evaluate(model, Xtr, ttr, etr, Xte, tte, ete, name):
    risk = model.predict_risk(Xte)
    out = {"model": name, "c_index": M.concordance_index(tte, ete, risk)}
    max_t = tte[ete == 1].max() if ete.sum() else tte.max()
    for h in HORIZONS:
        if h < max_t and h < tte.max():
            S = model.predict_survival(Xte, [h])[:, 0]
            out[f"brier_{h}m"] = M.brier_score(ttr, etr, tte, ete, S, h)
    # Brier tham chieu: Kaplan-Meier (khong dung dac trung) -> Brier ma model phai thang
    kt, ks = M.kaplan_meier(ttr, etr)
    for h in HORIZONS:
        if f"brier_{h}m" in out:
            S0 = np.full(len(tte), float(M.step_eval(kt, ks, h)))
            out[f"brier_km_{h}m"] = M.brier_score(ttr, etr, tte, ete, S0, h)
    return out


def random_search(Xtr, ttr, etr, Xva, tva, eva, n_trials, seed):
    """Random search nho tren tap validation (theo tinh than bai bao DeepSurv)."""
    rng = np.random.default_rng(seed)
    best, best_cfg = -np.inf, None
    for i in range(n_trials):
        cfg = dict(
            hidden=tuple([int(rng.choice([16, 32, 64, 128]))] * int(rng.choice([1, 2, 3]))),
            dropout=float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.5])),
            weight_decay=float(10 ** rng.uniform(-5, -2)),
            lr=float(10 ** rng.uniform(-4, -2)),
            activation=str(rng.choice(["relu", "selu", "tanh"])),
        )
        m = DeepSurv(**cfg, patience=40, max_epochs=600, seed=seed).fit(Xtr, ttr, etr, Xva, tva, eva)
        score = max(m.history_["val_cindex"])
        if score > best:
            best, best_cfg = score, cfg
        print(f"  trial {i+1:2d}/{n_trials} val C={score:.3f} {cfg}")
    print(f"=> best val C={best:.3f}: {best_cfg}")
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="CSV that (1 dong / benh nhan). Mac dinh: du lieu gia lap")
    ap.add_argument("--time-col", default="time")
    ap.add_argument("--event-col", default="event")
    ap.add_argument("--patient-col", default=None)
    ap.add_argument("--split-csv", help="CSV phan tap co dinh (RID hoac --patient-col, va cot split)")
    ap.add_argument("--tier", default="A+B+C", choices=list(TIERS))
    ap.add_argument("--seeds", type=int,
                    help="so lan chay (mac dinh 3, hoac 1 voi --split-csv)")
    ap.add_argument("--search", type=int, default=0, help="so trial random search (0 = dung cau hinh mac dinh)")
    ap.add_argument("--n", type=int, default=800, help="so benh nhan gia lap")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.split_csv:
        if not args.csv:
            ap.error("--split-csv requires --csv.")
        args.patient_col = args.patient_col or "RID"
    if args.seeds is None:
        args.seeds = 1 if args.split_csv else 3
    if args.seeds < 1:
        ap.error("--seeds must be positive.")

    if args.csv:
        df = pd.read_csv(args.csv, dtype={args.patient_col: "string"} if args.split_csv else None)
        df = df.rename(columns={args.time_col: "time", args.event_col: "event"})
    else:
        df = make_synthetic_adni(args.n, seed=0)
        print("[!] Dung DU LIEU GIA LAP - ket qua khong co y nghia lam sang.")
    cols = TIERS[args.tier]
    fixed_parts = None
    if args.split_csv:
        if not (np.isfinite(df["time"]) & (df["time"] > 0)).all():
            ap.error("Survival times must be positive and finite with --split-csv.")
        fixed_parts = fixed_patient_split(df, args.split_csv, args.patient_col)
        for name, part in zip(SPLIT_NAMES, fixed_parts):
            events = part["event"]
            if not events.isin([0, 1]).all() or not events.eq(1).any():
                ap.error(f"{name} must have only labels 0 and 1, with at least one event.")
            print(f"{name}: n={len(part)}, events={int(events.sum())}")
    else:
        df = df[df["time"] > 0].reset_index(drop=True)
    print(f"N={len(df)}, su kien={int(df.event.sum())} ({df.event.mean():.0%}), "
          f"so dac trung={len(cols)}, EPV ~ {df.event.sum() / len(cols):.1f}")

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for seed in range(args.seeds):
        tr, va, te = fixed_parts or split(df, "event", seed, args.patient_col)
        Xtr, Xva, Xte = preprocess(tr, va, te, cols)
        a = lambda d: (d["time"].values.astype(float), d["event"].values.astype(int))
        (ttr, etr), (tva, eva), (tte, ete) = a(tr), a(va), a(te)

        cfg = {}
        if args.search:
            cfg = random_search(Xtr, ttr, etr, Xva, tva, eva, args.search, seed)
        models = {
            "Cox tuyen tinh (MLP khong lop an)": DeepSurv(hidden=(), dropout=0, weight_decay=1e-3,
                                                          lr=1e-2, seed=seed),
            "DeepSurv MLP": DeepSurv(**(cfg or dict(hidden=(32, 32), dropout=0.2, weight_decay=1e-3,
                                                    lr=1e-3)), seed=seed),
        }
        for name, m in models.items():
            m.fit(Xtr, ttr, etr, Xva, tva, eva)
            r = evaluate(m, Xtr, ttr, etr, Xte, tte, ete, name)
            r.update(seed=seed, best_epoch=m.best_epoch_)
            rows.append(r)
            if seed == 0 and name == "DeepSurv MLP":
                np.save(os.path.join(args.out, "test_risk_seed0.npy"), m.predict_risk(Xte))
                _plots(m, Xte, tte, ete, args.out)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "metrics_per_seed.csv"), index=False)
    num = [c for c in res.columns if c not in ("model", "seed")]
    summ = res.groupby("model")[num].agg(["mean", "std"]).round(3)
    if args.seeds == 1:
        print("\n=== Ket qua tren tap TEST ===")
        print(res.to_string(index=False))
    else:
        print("\n=== Ket qua tren tap TEST (mean, sd qua cac seed) ===")
        print(summ.T.to_string())
    summ.to_csv(os.path.join(args.out, "metrics_summary.csv"))
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)


def _plots(model, Xte, tte, ete, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) Learning curves
    h = model.history_
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h["train_loss"], label="train")
    ax[0].plot(h["val_loss"], label="val")
    ax[0].axvline(model.best_epoch_, ls="--", c="gray")
    ax[0].set(title="Cox loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(h["val_cindex"])
    ax[1].set(title="Validation C-index", xlabel="epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curves.png"), dpi=150)
    plt.close(fig)

    # 2) Kaplan-Meier theo 3 nhom nguy co (tertile) tren tap test
    risk = model.predict_risk(Xte)
    q = np.quantile(risk, [1 / 3, 2 / 3])
    grp = np.digitize(risk, q)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for g, lab in enumerate(["thap", "trung binh", "cao"]):
        mk = grp == g
        if mk.sum() > 1:
            kt, ks = M.kaplan_meier(tte[mk], ete[mk])
            ax.step(kt, ks, where="post", label=f"nguy co {lab} (n={mk.sum()})")
    ax.set(xlabel="thang", ylabel="ti le chua chuyen doi sang AD", ylim=(0, 1.02),
           title="Kaplan-Meier theo nhom nguy co (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "km_risk_groups.png"), dpi=150)
    plt.close(fig)

    # 3) Hieu chinh (calibration) tai 24 thang: du doan vs KM thuc te theo 5 nhom
    h24 = 24
    p = model.predict_event_prob(Xte, h24)
    bins = np.array_split(np.argsort(p), 5)
    pred, obs = [], []
    for b in bins:
        kt, ks = M.kaplan_meier(tte[b], ete[b])
        pred.append(p[b].mean())
        obs.append(1 - float(M.step_eval(kt, ks, h24)))
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(pred, obs, "o-")
    ax.set(xlabel="xac suat du doan (24 thang)", ylabel="ti le thuc te (KM)",
           title="Calibration @24 thang", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calibration_24m.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
