"""
run_tuned.py - tinh chinh sieu tham so cho Logistic Regression, Random Forest, MLP va so voi cau hinh mac dinh.

Quy trinh, lap lai cho tung moc H va tung lan chia (seed):
  1. Chia train/val/test nhu run_all.py (tap test KHONG duoc dung de chon sieu tham so).
  2. Random search: lay --trials cau hinh ngau nhien; moi cau hinh duoc cham bang cross-validation
     (--cv phan) CHI TREN TAP TRAIN, thuoc do chon = ROC-AUC trung binh. Tien xu ly fit lai trong tung phan;
     MLP dung 20% cua phan train de early stopping.
  3. Huan luyen lai cau hinh tot nhat tren train (MLP early stopping bang tap val) va danh gia tren test,
     canh ben cau hinh mac dinh (cung du lieu, cung tap test).
Ket qua: tuned_results.xlsx (summary, delta_auc, best_params, per_seed), figures/tuned_model_comparison.png
va config.json trong thu muc cua lan chay (xem common.py).

Chay (tu goc du an hoac trong ml_classification/):
    python ml_classification/run_tuned.py --data-dir results/cohort --data adni_baseline --tier A --patient-col RID --horizon 24
Thoi gian chay: kha lau (MLP cham nhat). Thu nho bang --trials 5 --cv 3 --seeds 1; tang len khi chay chinh thuc.
Luu y: tap test nho -> cai thien cua cau hinh tinh chinh co the nam trong sai so; so sanh bang cot delta_auc.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import (METRICS, add_common_args, add_label, evaluate, load_cohort, make_split, plot_auc_comparison,
                    prepare_run_dir, preprocess, save_config)
from logistic_regression import LogisticModel
from mlp_model import MLPClassifier
from random_forest import RandomForestModel

TITLE = "tuned"


# ----------------------------------------------------------------------------- khong gian tim kiem
def sample_lr(rng):
    return dict(C=float(10 ** rng.uniform(-3, 2)))


def sample_rf(rng):
    pick = lambda opts: opts[int(rng.integers(len(opts)))]
    return dict(n_estimators=pick([200, 400]), max_depth=pick([None, 3, 5, 8]),
                min_samples_leaf=pick([1, 3, 5, 10, 20]), max_features=pick(["sqrt", 0.5, 1.0]))


def sample_mlp(rng):
    pick = lambda opts: opts[int(rng.integers(len(opts)))]
    return dict(hidden=pick([(16,), (32,), (64,), (32, 16), (64, 32), (32, 32)]),
                dropout=pick([0.0, 0.1, 0.2, 0.3, 0.5]), lr=float(10 ** rng.uniform(-3.5, -2)),
                weight_decay=float(10 ** rng.uniform(-5, -2)), batch_size=pick([32, 64, 128]))


# ten -> (ham lay mau, ham tao mo hinh tu tham so, mo hinh mac dinh, can tap val de early stopping?)
MODELS = {
    "Logistic Regression": (sample_lr, lambda p, s: LogisticModel(seed=s, **p), lambda s: LogisticModel(seed=s), False),
    "Random Forest": (sample_rf, lambda p, s: RandomForestModel(seed=s, **p), lambda s: RandomForestModel(seed=s), False),
    "MLP": (sample_mlp, lambda p, s: MLPClassifier(seed=s, **p), lambda s: MLPClassifier(seed=s), True),
}


def cv_auc(df_tr, cols, build, params, seed, n_splits, needs_val):
    """ROC-AUC trung binh qua cac phan cross-validation (chi tren tap train)."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    aucs = []
    for fit_idx, hold_idx in skf.split(df_tr, df_tr["label"]):
        fit, hold = df_tr.iloc[fit_idx], df_tr.iloc[hold_idx]
        if needs_val:  # MLP: lay 20% de early stopping, KHONG dung phan hold
            fit, es = train_test_split(fit, test_size=0.2, stratify=fit["label"], random_state=seed)
            Xf, Xe, Xh = preprocess(fit, es, hold, cols)
            model = build(params, seed).fit(Xf, fit["label"].values, Xe, es["label"].values)
        else:
            Xf, _, Xh = preprocess(fit, hold, hold, cols)
            model = build(params, seed).fit(Xf, fit["label"].values)
        aucs.append(roc_auc_score(hold["label"], model.predict_proba(Xh)))
    return float(np.mean(aucs))


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--trials", type=int, default=15, help="so cau hinh thu cho moi mo hinh, moi lan chia")
    ap.add_argument("--cv", type=int, default=5, help="so phan cross-validation tren tap train")
    args = ap.parse_args()

    df, cols, name = load_cohort(args)
    prepare_run_dir(args, name, cols, TITLE)
    save_config(args, df, cols, name, TITLE, extra=dict(trials=args.trials, cv=args.cv))
    print(f"N={len(df)}, event={int(df.event.sum())} ({df.event.mean():.0%}), so dac trung goc={len(cols)}")
    print(f"Moi (H, seed, mo hinh): {args.trials} cau hinh x {args.cv}-fold CV tren tap train\n")

    rows, best_rows, t0 = [], [], time.time()
    for H in args.horizon:
        for seed in range(args.seeds):
            tr, va, te = (add_label(x, H) for x in make_split(df, seed))
            Xtr, Xva, Xte = preprocess(tr, va, te, cols)
            if seed == 0 and te["label"].sum() < 20:
                print(f"[!] H={H}: tap test chi co {int(te['label'].sum())} nhan 1 -> ket qua khong on dinh")
            for k, (mname, (sampler, build, default, needs_val)) in enumerate(MODELS.items()):
                base = dict(model=mname, horizon=H, seed=seed, n_test=len(te), pos_rate_test=float(te["label"].mean()))
                m0 = default(seed).fit(Xtr, tr["label"].values, Xva, va["label"].values)
                rows.append({**base, "setting": "default", **evaluate(te["label"].values, m0.predict_proba(Xte), args.threshold)})

                rng = np.random.default_rng([seed, H, k])
                best_auc, best_params = -np.inf, None
                for _ in range(args.trials):
                    params = sampler(rng)
                    score = cv_auc(tr, cols, build, params, seed, args.cv, needs_val)
                    if score > best_auc:
                        best_auc, best_params = score, params
                m1 = build(best_params, seed).fit(Xtr, tr["label"].values, Xva, va["label"].values)
                r1 = evaluate(te["label"].values, m1.predict_proba(Xte), args.threshold)
                rows.append({**base, "setting": "tuned", "cv_auc": best_auc, **r1})
                best_rows.append(dict(horizon=H, seed=seed, model=mname, cv_auc=best_auc,
                                      params=json.dumps(best_params, default=str)))
                d0 = rows[-2]["roc_auc"]
                print(f"[H={H} seed={seed}] {mname:<20} test AUC default {d0:.3f} -> tuned {r1['roc_auc']:.3f} "
                      f"(CV AUC {best_auc:.3f})  [{time.time() - t0:.0f}s]")

    res = pd.DataFrame(rows)
    keys = ["horizon", "model", "setting"]
    summ = res.groupby(keys, sort=False)[METRICS].agg(["mean", "std"])
    pretty = summ.index.to_frame(index=False)
    for m in METRICS:
        pretty[m] = [f"{a:.3f} ± {0 if np.isnan(b) else b:.3f}" for a, b in zip(summ[(m, "mean")], summ[(m, "std")])]

    # chenh lech ROC-AUC (tuned - default) theo cap cung seed
    wide = res.pivot_table(index=["horizon", "model", "seed"], columns="setting", values="roc_auc").reset_index()
    wide["delta_auc"] = wide["tuned"] - wide["default"]
    delta = (wide.groupby(["horizon", "model"], sort=False)
             .agg(auc_default=("default", "mean"), auc_tuned=("tuned", "mean"),
                  delta_mean=("delta_auc", "mean"), delta_sd=("delta_auc", "std")).reset_index())

    xlsx = os.path.join(args.run_dir, f"{TITLE}_results.xlsx")
    with pd.ExcelWriter(xlsx) as w:
        pretty.to_excel(w, sheet_name="summary", index=False)
        delta.to_excel(w, sheet_name="delta_auc", index=False)
        pd.DataFrame(best_rows).to_excel(w, sheet_name="best_params", index=False)
        res.to_excel(w, sheet_name="per_seed", index=False)
    os.makedirs(os.path.join(args.run_dir, "figures"), exist_ok=True)
    plot_auc_comparison(res, os.path.join(args.run_dir, "figures", f"{TITLE}_model_comparison.png"), hue="setting")

    print("\n=== Thay doi ROC-AUC tren tap TEST: tinh chinh - mac dinh (mean, sd qua cac lan chia) ===")
    print(delta.round(3).to_string(index=False))
    print(f"\nThu muc ket qua cua lan chay nay: {args.run_dir}")


if __name__ == "__main__":
    main()
