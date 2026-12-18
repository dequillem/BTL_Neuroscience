"""
run_experiment.py - Clinical-vector DeepSurv (MLP + Cox loss) va Cox tuyen tinh.
Day la prototype tabular de tham chieu; khong phai CNN + DeepSurv tren MRI.

Pipeline: doc du lieu -> chia 60/20/20 theo benh nhan (phan tang theo event) -> tien xu ly
(impute median + chuan hoa, fit CHI tren train) -> huan luyen -> danh gia tren tap test:
C-index, Brier (IPCW) tai 12/24/36 thang so voi baseline Kaplan-Meier. Xuat CSV va hinh
(learning curve, Kaplan-Meier + duong song sot du doan theo nhom nguy co, calibration) vao MOT THU MUC
RIENG CHO MOI LAN CHAY: <goc du an>/results/deepsurv/<ten_lan_chay>/ (khong ghi de lan truoc).
Ngoai C-index/Brier con co AUC@12/24/36 thang (cung quy tac nhan voi ml_classification, cung benh
nhan test) de so sanh truc tiep voi Logistic/RF/MLP phan loai.

Cach chay:
    python run_experiment.py --data synthetic      # du lieu gia lap, ~10 giay, de thu code
    python run_experiment.py                       # hien menu chon file .csv trong thu muc du lieu
    python run_experiment.py --list                # liet ke cac bo du lieu
    python run_experiment.py --data adni_baseline --tier A --seeds 5
    python run_experiment.py --data-dir "D:/adni" --data adni_baseline
    python run_experiment.py --data synthetic --search 20   # random search sieu tham so tren validation
    python run_experiment.py --data adni_baseline --run-name dsv_A_v1   # tu dat ten thu muc ket qua

Du lieu that (CHI CHAY CUC BO, khong dua len dich vu ben ngoai): file .csv 1 dong / benh nhan, chi gom
dac trung tai baseline, co cot thoi gian (thang, > 0) va cot su kien (1 = chuyen sang AD, 0 = kiem duyet).
Ten cot khai bao trong datasets.json (xem datasets.py); danh sach dac trung la "features" trong json hoac
nhom TIERS (ten cot trong TIERS la GIA DINH, sua cho khop file that). File cohort nay do nguoi phu trach
du lieu tao tu cac bang ADNI goc (tham khao build_cohort.py).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import metrics as M
from deepsurv import DeepSurv
from datasets import DEFAULTS, choose, list_datasets
from synthetic_data import TIERS, make_synthetic_adni

HORIZONS = (12, 24, 36)
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)  # goc du an (giong ml_classification/common.py)
DEFAULT_OUT = os.path.join(PROJECT, "results", "deepsurv")


def split(df, event_col, seed, patient_col=None):
    """60/20/20, phan tang theo su kien. Moi benh nhan chi 1 dong -> khong ro ri."""
    if patient_col is not None and df[patient_col].duplicated().any():
        raise ValueError("Co benh nhan xuat hien nhieu dong - phai gop ve 1 dong/benh nhan (baseline).")
    tr, rest = train_test_split(df, test_size=0.4, stratify=df[event_col], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest[event_col], random_state=seed)
    return tr, va, te


def preprocess(tr, va, te, cols):
    """Fit CHI tren train (tranh ro ri), them cot danh dau thieu."""
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(tr[cols])
    sc = StandardScaler().fit(imp.transform(tr[cols]))
    f = lambda d: sc.transform(imp.transform(d[cols])).astype(np.float32)
    return f(tr), f(va), f(te)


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
    # AUC cua bai toan phan loai "chuyen doi trong H thang" (cung quy tac nhan + cung benh nhan test voi ML)
    for h in HORIZONS:
        auc, n, npos, nneg = M.binary_auc_at_horizon(tte, ete, model.predict_event_prob(Xte, h), h)
        out[f"auc_{h}m"] = auc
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
    ap.add_argument("--data", default=None,
                    help="ten file trong thu muc data/ (khong can .csv) hoac 'synthetic'. "
                         "Bo trong = hien menu chon")
    ap.add_argument("--data-dir", default=None,
                    help="thu muc chua cac file .csv (mac dinh: ./data, ../data hoac bien moi truong DEEPSURV_DATA_DIR)")
    ap.add_argument("--list", action="store_true", help="liet ke cac bo du lieu trong data/ roi thoat")
    ap.add_argument("--csv", default=None, help="(tuy chon) duong dan CSV bat ky, bo qua menu data/")
    ap.add_argument("--time-col", default=None)
    ap.add_argument("--event-col", default=None)
    ap.add_argument("--patient-col", default=None)
    ap.add_argument("--tier", default=None, choices=list(TIERS))
    ap.add_argument("--seeds", type=int, default=3, help="so lan chia/huan luyen lai (bao cao mean +- sd)")
    ap.add_argument("--search", type=int, default=0, help="so trial random search (0 = dung cau hinh mac dinh)")
    ap.add_argument("--n", type=int, default=800, help="so benh nhan gia lap")
    ap.add_argument("--out", default=None,
                    help="thu muc GOC chua cac lan chay (mac dinh <goc du an>/results/deepsurv)")
    ap.add_argument("--run-name", default=None,
                    help="ten thu muc cho lan chay nay (mac dinh: deepsurv_<data>_f<so dac trung>_<thoi gian>)")
    args = ap.parse_args()
    args.tier_explicit = args.tier is not None  # --tier tren dong lenh thang "features" trong json

    if args.list:
        list_datasets(args.data_dir)
        return
    if args.csv:  # duong dan tu do (cach cu)
        name, conf = os.path.splitext(os.path.basename(args.csv))[0], dict(DEFAULTS, path=args.csv)
    else:
        name, conf = choose(args.data, args.data_dir)
    if conf is None:
        df = make_synthetic_adni(args.n, seed=0)
        print("[!] Dung DU LIEU GIA LAP - ket qua khong co y nghia lam sang.")
    else:
        # tham so dong lenh (neu co) ghi de len cau hinh trong datasets.json
        tcol = args.time_col or conf["time_col"]
        ecol = args.event_col or conf["event_col"]
        args.patient_col = args.patient_col or conf["patient_col"]
        args.tier = args.tier or conf["tier"]
        print(f"Doc du lieu: {conf['path']}")
        df = pd.read_csv(conf["path"])
        df = df.rename(columns={tcol: "time", ecol: "event"})
    args.tier = args.tier or DEFAULTS["tier"]
    args.data_name = name
    # danh sach dac trung: "features" trong datasets.json (neu co) > tier trong TIERS
    feats = conf.get("features") if conf else None
    if feats and not args.tier_explicit:
        missing = [c for c in feats if c not in df.columns]
        if missing:
            raise SystemExit(f"Cot dac trung khong co trong file: {missing}. Cac cot hien co: {list(df.columns)}")
        cols = list(feats)
    else:
        cols = TIERS[args.tier]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise SystemExit(f"Tier {args.tier} can cac cot {missing} nhung file khong co. "
                             f"Khai bao \"features\" trong datasets.json hoac sua TIERS.")
    df = df[df["time"] > 0].reset_index(drop=True)
    print(f"N={len(df)}, su kien={int(df.event.sum())} ({df.event.mean():.0%}), "
          f"so dac trung={len(cols)}, EPV ~ {df.event.sum() / len(cols):.1f}")

    run_dir = os.path.join(args.out or DEFAULT_OUT,
                           args.run_name or f"deepsurv_{name}_f{len(cols)}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    args.run_dir = run_dir
    print(f"Ket qua se luu o: {run_dir}")

    rows, cfg_search = [], {}
    for seed in range(args.seeds):
        tr, va, te = split(df, "event", seed, args.patient_col)
        Xtr, Xva, Xte = preprocess(tr, va, te, cols)
        a = lambda d: (d["time"].values.astype(float), d["event"].values.astype(int))
        (ttr, etr), (tva, eva), (tte, ete) = a(tr), a(va), a(te)

        cfg = {}
        if args.search:
            cfg = random_search(Xtr, ttr, etr, Xva, tva, eva, args.search, seed)
            cfg_search[seed] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
        models = {
            "Cox tuyen tinh (MLP khong lop an)": DeepSurv(hidden=(), dropout=0, weight_decay=1e-3,
                                                          lr=1e-2, seed=seed),
            "DeepSurv MLP": DeepSurv(**(cfg or dict(hidden=(32, 32), dropout=0.2, weight_decay=1e-3,
                                                    lr=1e-3)), seed=seed),
        }
        for mname, m in models.items():
            m.fit(Xtr, ttr, etr, Xva, tva, eva)
            r = evaluate(m, Xtr, ttr, etr, Xte, tte, ete, mname)
            r.update(seed=seed, best_epoch=m.best_epoch_)
            rows.append(r)
            if seed == 0 and mname == "DeepSurv MLP":
                np.save(os.path.join(run_dir, "test_risk_seed0.npy"), m.predict_risk(Xte))
                _plots(m, Xte, tte, ete, run_dir)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(run_dir, "metrics_per_seed.csv"), index=False)
    num = [c for c in res.columns if c not in ("model", "seed")]
    summ = res.groupby("model")[num].agg(["mean", "std"]).round(3)
    print("\n=== Ket qua tren tap TEST (mean, sd qua cac seed) ===")
    print(summ.T.to_string())
    summ.to_csv(os.path.join(run_dir, "metrics_summary.csv"))
    cfg = dict(script="run_experiment.py", dataset=name, run_time=time.strftime("%Y-%m-%d %H:%M:%S"),
               n_patients=int(len(df)), n_events=int(df["event"].sum()), features=list(cols), seeds=args.seeds,
               search_trials=args.search, best_search_config=cfg_search or None,
               args={k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, list, type(None)))},
               versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
    try:
        import torch
        cfg["versions"]["torch"] = torch.__version__
    except ImportError:
        pass
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nDa luu: {run_dir}")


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

    # 2b) Duong song sot DU DOAN trung binh theo nhom nguy co vs Kaplan-Meier thuc te
    grid = np.linspace(0, float(min(tte.max(), model.max_time_)), 200)
    S = model.predict_survival(Xte, grid)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for g, (lab, col) in enumerate(zip(["thap", "trung binh", "cao"], ["C0", "C1", "C3"])):
        mk = grp == g
        if mk.sum() > 1:
            ax.plot(grid, S[mk].mean(axis=0), color=col, label=f"du doan - nguy co {lab}")
            kt, ks = M.kaplan_meier(tte[mk], ete[mk])
            ax.step(kt, ks, where="post", color=col, ls="--", alpha=0.7)
    ax.plot([], [], "k--", label="Kaplan-Meier thuc te (net dut)")
    ax.set(xlabel="thang", ylabel="S(t): ti le chua chuyen doi sang AD", ylim=(0, 1.02),
           title="Duong song sot du doan vs thuc te (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "predicted_survival_curves.png"), dpi=150)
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
