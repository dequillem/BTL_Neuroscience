"""
compare_all.py - Gop ket qua ml_classification va DeepSurv thanh MOT bang ROC-AUC chung cho bao cao.

Doc (KHONG chay lai mo hinh, chi doc file ket qua da co):
  --ml        file *_results.xlsx (sheet per_seed) hoac *_per_seed*.csv cua ml_classification, hoac thu muc chua chung
  --deepsurv  file metrics_per_seed.csv cua run_experiment.py (DeepSurv), hoac thu muc lan chay chua no

Ghep theo (horizon, seed): cung seed => cung cach chia benh nhan => cung tap test (xem README hai phan).
Dau ra (--out, mac dinh results/comparison/):
    auc_comparison.csv / .md / .tex   bang ROC-AUC mean +- sd theo H va mo hinh (best in dam trong .tex)
    paired_vs_<ref>.csv               chenh lech AUC cua tung mo hinh so voi mo hinh tham chieu, tinh THEO CAP seed
    survival_metrics.csv / .md        C-index va Brier (mo hinh vs baseline Kaplan-Meier) cua hai mo hinh song sot
    auc_comparison.png                hinh so sanh (cham = tung seed, thanh = mean +- sd)

Cach chay (tu goc du an):
    python deepsurv_mlp/compare_all.py --ml results/ml_classification/<lan_chay> --deepsurv results/deepsurv/<lan_chay>
    
    python deepsurv_mlp/run_pipeline.py --data adni_baseline --data-dir results/cohort --seeds 5

Luu y dien giai: cac seed dung chung du lieu nen khong doc lap; sd va chenh lech theo cap chi mang tinh tham khao,
khong phai kiem dinh thong ke. Chenh lech nho hon sd => coi la ngang nhau.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ML_NAMES = {"Logistic Regression": "Logistic Regression", "Random Forest": "Random Forest", "MLP": "MLP (phan loai)"}
DS_NAMES = {"Cox tuyen tinh (MLP khong lop an)": "Cox tuyen tinh", "DeepSurv MLP": "DeepSurv MLP"}
FAMILY = {"Logistic Regression": "phan loai", "Random Forest": "phan loai", "MLP (phan loai)": "phan loai",
          "Cox tuyen tinh": "song sot", "DeepSurv MLP": "song sot"}
ORDER = ["Logistic Regression", "Random Forest", "MLP (phan loai)", "Cox tuyen tinh", "DeepSurv MLP"]
HORIZONS = (12, 24, 36)


def _find(path: Path, patterns) -> Path:
    if path.is_file():
        return path
    for pat in patterns:
        hits = sorted(path.glob(pat))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise SystemExit(f"{path}: co nhieu file khop {pat}: {[h.name for h in hits]}. Chi ro file bang --ml/--deepsurv.")
    raise SystemExit(f"Khong tim thay file ket qua trong {path} (tim: {patterns}).")


def load_ml(path: str) -> pd.DataFrame:
    f = _find(Path(path), ["*_results.xlsx", "*per_seed*.csv"])
    d = pd.read_excel(f, sheet_name="per_seed") if f.suffix == ".xlsx" else pd.read_csv(f)
    need = {"model", "horizon", "seed", "roc_auc"}
    if need - set(d.columns):
        raise SystemExit(f"{f.name}: thieu cot {sorted(need - set(d.columns))}")
    d = d.assign(model=d["model"].map(lambda m: ML_NAMES.get(m, m)))
    return d[["model", "horizon", "seed", "roc_auc"]]


def load_ds(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = _find(Path(path), ["metrics_per_seed.csv"])
    d = pd.read_csv(f)
    d["model"] = d["model"].map(lambda m: DS_NAMES.get(m, m))
    long = pd.concat([d.rename(columns={f"auc_{h}m": "roc_auc"}).assign(horizon=h)[["model", "horizon", "seed", "roc_auc"]]
                      for h in HORIZONS if f"auc_{h}m" in d.columns], ignore_index=True)
    if long.empty:
        raise SystemExit(f"{f.name}: khong co cot auc_12m/24m/36m - chay lai run_experiment.py ban moi (deepsurv_mlp_3).")
    return long, d


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """Bang markdown; khong can goi tabulate (to_markdown cua pandas doi tabulate)."""
    d = df.reset_index() if index else df
    cols = [str(x) for x in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def mean_sd(x) -> str:
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.3f}"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # console Windows khong in duoc "±" o moi bang ma
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ml", required=True)
    ap.add_argument("--deepsurv", required=True)
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "comparison")
    ap.add_argument("--ref", default="DeepSurv MLP", help="mo hinh tham chieu cho so sanh theo cap")
    a = ap.parse_args()

    ml = load_ml(a.ml)
    ds, ds_raw = load_ds(a.deepsurv)
    allr = pd.concat([ml, ds], ignore_index=True)
    allr["horizon"] = allr["horizon"].astype(int)

    s_ml, s_ds = set(ml["seed"]), set(ds["seed"])
    common = sorted(s_ml & s_ds)
    if s_ml != s_ds:
        print(f"[!] Seed khong trung: ML {sorted(s_ml)} vs DeepSurv {sorted(s_ds)}. Chi dung seed chung {common}.")
    if not common:
        raise SystemExit("Khong co seed chung - khong the so sanh cung tap test.")
    allr = allr[allr["seed"].isin(common)]
    hs = [h for h in HORIZONS if h in set(ml["horizon"]) & set(ds["horizon"])]
    allr = allr[allr["horizon"].isin(hs)]
    models = [m for m in ORDER if m in set(allr["model"])] + sorted(set(allr["model"]) - set(ORDER))
    print(f"Ghep {len(models)} mo hinh x H={hs} x seed={common}")

    # ---- bang ROC-AUC chung
    rows = []
    for h in hs:
        for m in models:
            x = allr[(allr.horizon == h) & (allr.model == m)].sort_values("seed")["roc_auc"].values
            if len(x):
                rows.append(dict(horizon=h, model=m, family=FAMILY.get(m, ""), n_seeds=len(x),
                                 auc_mean=x.mean(), auc_sd=x.std(ddof=1) if len(x) > 1 else 0.0))
    tab = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out / "auc_comparison.csv", index=False)

    wide = tab.assign(cell=[f"{m:.3f} ± {s:.3f}" for m, s in zip(tab.auc_mean, tab.auc_sd)]) \
              .pivot(index="model", columns="horizon", values="cell").reindex(models)
    wide.columns = [f"H={h} thang" for h in wide.columns]
    (a.out / "auc_comparison.md").write_text(md_table(wide) + "\n", encoding="utf-8")

    best = tab.loc[tab.groupby("horizon")["auc_mean"].idxmax()].set_index("horizon")["model"].to_dict()
    lines = [r"\begin{tabular}{l" + "c" * len(hs) + "}", r"\toprule",
             "Mo hinh & " + " & ".join(f"H={h}" for h in hs) + r" \\", r"\midrule"]
    for m in models:
        cells = []
        for h in hs:
            r = tab[(tab.horizon == h) & (tab.model == m)]
            c = f"{r.auc_mean.iloc[0]:.3f} $\\pm$ {r.auc_sd.iloc[0]:.3f}" if len(r) else "--"
            cells.append(r"\textbf{" + c + "}" if best.get(h) == m else c)
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (a.out / "auc_comparison.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- so sanh theo cap seed voi mo hinh tham chieu
    if a.ref in models:
        pr = []
        for h in hs:
            ref = allr[(allr.horizon == h) & (allr.model == a.ref)].set_index("seed")["roc_auc"]
            for m in models:
                if m == a.ref:
                    continue
                x = allr[(allr.horizon == h) & (allr.model == m)].set_index("seed")["roc_auc"]
                d = (x - ref).dropna()
                if len(d):
                    pr.append(dict(horizon=h, model=m, ref=a.ref, mean_diff=d.mean(),
                                   sd_diff=d.std(ddof=1) if len(d) > 1 else np.nan, n_seeds=len(d),
                                   seeds_model_higher=int((d > 0).sum())))
        pd.DataFrame(pr).to_csv(a.out / f"paired_vs_{a.ref.replace(' ', '_')}.csv", index=False)

    # ---- chi so rieng cua mo hinh song sot
    sv = []
    for m, g in ds_raw[ds_raw["seed"].isin(common)].groupby("model"):
        row = {"model": m, "c_index": mean_sd(g["c_index"])}
        for h in HORIZONS:
            if f"brier_{h}m" in g and f"brier_km_{h}m" in g:
                row[f"brier_{h}m (KM)"] = f"{mean_sd(g[f'brier_{h}m'].dropna())} ({g[f'brier_km_{h}m'].dropna().mean():.3f})"
        sv.append(row)
    sv = pd.DataFrame(sv)
    sv.to_csv(a.out / "survival_metrics.csv", index=False)
    (a.out / "survival_metrics.md").write_text(md_table(sv, index=False) + "\n", encoding="utf-8")

    # ---- hinh
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]
    fig, axes = plt.subplots(1, len(hs), figsize=(3.6 * len(hs), 3.8), sharey=True, squeeze=False)
    for ax, h in zip(axes[0], hs):
        for i, m in enumerate(models):
            x = allr[(allr.horizon == h) & (allr.model == m)]["roc_auc"].values
            if not len(x):
                continue
            mk = "o" if FAMILY.get(m) == "phan loai" else "s"
            ax.scatter(np.full(len(x), i) + np.linspace(-0.12, 0.12, len(x)), x, s=14, color=colors[i % 7], alpha=0.45, marker=mk)
            ax.errorbar(i, x.mean(), yerr=x.std(ddof=1) if len(x) > 1 else 0, color=colors[i % 7], marker=mk, ms=7, capsize=3, lw=1.5)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"H = {h} thang")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("ROC-AUC (tap test)")
    fig.suptitle("ROC-AUC: phan loai (tron) vs song sot (vuong); cham = tung seed, thanh = mean ± sd", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out / "auc_comparison.png", dpi=200)
    plt.close(fig)

    print("\n" + wide.to_string())
    print(f"\nDa ghi vao {a.out}")


if __name__ == "__main__":
    main()