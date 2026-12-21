"""
run_pipeline.py - MOT LENH chay ml_classification + DeepSurv (cung seed, cung du lieu) roi tu dong gop bang so sanh.

Khong can tim/dien duong dan thu muc ket qua: script tu dat ten lan chay, tu tim file ket qua vua tao, roi goi compare_all.

Chay (tu goc du an, hoac bat ky dau):
    python deepsurv_mlp/run_pipeline.py --data adni_baseline --data-dir results/cohort --seeds 5
    python deepsurv_mlp/run_pipeline.py --data adni_baseline --data-dir results/cohort --seeds 5 --parallel
    python deepsurv_mlp/run_pipeline.py --data synthetic --seeds 2 --run-name thu            # thu nhanh voi du lieu gia lap

Ket qua (<run> = --run-name, mac dinh pipeline_<thoi gian>):
    results/ml_classification/<run>/   ket qua phan loai
    results/deepsurv/<run>/            ket qua DeepSurv
    results/comparison/<run>/          bang + hinh so sanh chung (auc_comparison.md/.tex/.png ...)

Tham so --data bat buoc (khong co menu, vi chay khong nguoi giam sat). --horizon, --tier, --patient-col duoc chuyen cho
ca hai phan. Moi mo hinh dung cung --seeds nen cung cach chia benh nhan => so sanh duoc.
Neu mot phan loi: in 20 dong cuoi cua log, khong gop bang. Log day du o results/comparison/<run>/logs/.
Du lieu ADNI that chi chay tren may nhom, khong dua len git/chat.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PY = sys.executable
# Windows: console dung cp1252/cp1258 nen chuong trinh con in "±" ra byte khac UTF-8. Ep con xuat UTF-8 va doc co xu ly loi.
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def supports(script: Path, flag: str) -> bool:
    """Ban code cua nhom co the cu/moi: kiem tra script co nhan tham so khong bang -h."""
    r = subprocess.run([PY, str(script), "-h"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=PROJECT, env=ENV)
    return flag in (r.stdout + r.stderr)


def newest(base: Path, patterns, since: float) -> Path | None:
    hits = [p for pat in patterns for p in base.rglob(pat) if p.is_file() and p.stat().st_mtime >= since - 1]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # console Windows khong in duoc het ky tu -> thay vi sap
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="ten bo du lieu (vd adni_baseline) hoac 'synthetic'")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--horizon", type=int, nargs="+", default=[12, 24, 36])
    ap.add_argument("--tier", default=None)
    ap.add_argument("--patient-col", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--parallel", action="store_true", help="chay ML va DeepSurv dong thoi (log ghi ra file)")
    ap.add_argument("--ref", default="DeepSurv MLP", help="mo hinh tham chieu cho so sanh theo cap")
    a = ap.parse_args()

    run = a.run_name or f"pipeline_{time.strftime('%Y%m%d-%H%M%S')}"
    res = PROJECT / "results"
    ml_script, ds_script = PROJECT / "ml_classification" / "run_all.py", HERE / "run_experiment.py"
    for s in (ml_script, ds_script):
        if not s.exists():
            raise SystemExit(f"Khong thay {s}")
    cmp_dir = res / "comparison" / run
    log_dir = cmp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    common = ["--data", a.data, "--seeds", str(a.seeds)]
    if a.data_dir:
        common += ["--data-dir", a.data_dir]
    if a.tier:
        common += ["--tier", a.tier]
    if a.patient_col:
        common += ["--patient-col", a.patient_col]

    def with_out(script: Path, base: Path):
        """Ban moi: --out <goc> --run-name <ten>; ban cu: --out <goc>/<ten>."""
        if supports(script, "--run-name"):
            return ["--out", str(base), "--run-name", run]
        return ["--out", str(base / run)]

    ml_base, ds_base = res / "ml_classification", res / "deepsurv"
    ml_cmd = [PY, str(ml_script), *common, "--horizon", *map(str, a.horizon), *with_out(ml_script, ml_base)]
    ds_cmd = [PY, str(ds_script), *common, *with_out(ds_script, ds_base)]

    start = time.time()
    jobs = {"ml_classification": ml_cmd, "deepsurv": ds_cmd}
    logs = {k: log_dir / f"{k}.log" for k in jobs}
    failed = []
    if a.parallel:
        procs = {k: subprocess.Popen(c, cwd=PROJECT, env=ENV, stdout=open(logs[k], "w", encoding="utf-8"),
                                     stderr=subprocess.STDOUT)
                 for k, c in jobs.items()}
        print(f"Dang chay song song: {', '.join(jobs)} (log: {log_dir})")
        for k, p in procs.items():
            if p.wait() != 0:
                failed.append(k)
    else:
        for k, c in jobs.items():
            print(f"\n=== Chay {k} ===", flush=True)
            with open(logs[k], "w", encoding="utf-8") as f:
                p = subprocess.Popen(c, cwd=PROJECT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace")
                for line in p.stdout:
                    sys.stdout.write(line)
                    f.write(line)
                if p.wait() != 0:
                    failed.append(k)
    for k in failed:
        print(f"\n[LOI] {k} that bai. 20 dong cuoi cua {logs[k]}:")
        print("".join(logs[k].read_text(encoding="utf-8", errors="replace").splitlines(True)[-20:]))
    if failed:
        raise SystemExit(1)

    ml_file = newest(ml_base / run if (ml_base / run).exists() else ml_base, ["*_results.xlsx"], start)
    ds_file = newest(ds_base / run if (ds_base / run).exists() else ds_base, ["metrics_per_seed.csv"], start)
    if not ml_file or not ds_file:
        raise SystemExit(f"Khong tim thay ket qua vua tao (ML: {ml_file}, DeepSurv: {ds_file}).")
    print(f"\nKet qua ML: {ml_file}\nKet qua DeepSurv: {ds_file}\n=== Gop bang so sanh ===", flush=True)
    r = subprocess.run([PY, str(HERE / "compare_all.py"), "--ml", str(ml_file), "--deepsurv", str(ds_file),
                        "--out", str(cmp_dir), "--ref", a.ref], cwd=PROJECT, env=ENV)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()