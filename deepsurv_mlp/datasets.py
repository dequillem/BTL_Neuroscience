"""
datasets.py - chon bo du lieu theo TEN thay vi go duong dan day du (dung cho run_experiment.py).

Cach dung:
1. Bo file .csv vao thu muc du lieu. Thu muc duoc chon theo thu tu uu tien:
     --data-dir "D:/adni"
     > bien moi truong DEEPSURV_DATA_DIR (ten bien dung chung cho ca hai du an)
     > ./data canh code (neu trong do co file .csv)
     > ../data ngoai thu muc du an (neu trong do co file .csv).
2. Chay `python run_experiment.py`  -> hien menu de chon (khi chay trong terminal), hoac
   `python run_experiment.py --data ten_file`   (khong can duoi .csv; `--data synthetic` = du lieu gia lap)
   `python run_experiment.py --list`            (chi liet ke).
   Khong co terminal (chay tu dong) va khong co --data -> dung du lieu gia lap.
3. (Tuy chon) neu ten cot khac mac dinh, khai bao trong  datasets.json  dat CUNG THU MUC voi cac file csv:
   {
     "adni_baseline": {"time_col": "TIME_MONTHS", "event_col": "CONVERTED",
                       "patient_col": "RID", "tier": "A"}
   }
   Khoa la ten file khong co duoi .csv. Thay cho tier co the liet ke thang cot dac trung:
   "features": ["SEX", "EDU", "MMSE"]  (neu co ca hai thi dung "features", tru khi truyen --tier tren dong lenh).
   Muc nao khong khai bao se dung mac dinh: time_col="time", event_col="event", khong kiem tra patient_col,
   tier "A+B+C", khong co "features".
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_VAR = "DEEPSURV_DATA_DIR"
DEFAULTS = {"time_col": "time", "event_col": "event", "patient_col": None, "tier": "A+B+C", "features": None}
SYNTHETIC = "synthetic"


def resolve_dir(data_dir: str | None = None) -> str:
    """Thu tu uu tien: --data-dir > bien moi truong DEEPSURV_DATA_DIR > ./data (neu co csv) > ../data (neu co csv)."""
    for cand in (data_dir, os.environ.get(ENV_VAR)):
        if cand:
            return os.path.abspath(os.path.expanduser(cand))
    cands = (os.path.join(HERE, "data"), os.path.join(os.path.dirname(HERE), "data"))
    for cand in cands:  # uu tien thu muc thuc su co file .csv
        if os.path.isdir(cand) and any(f.lower().endswith(".csv") for f in os.listdir(cand)):
            return cand
    return cands[0]


def discover(data_dir: str | None = None) -> dict:
    """Tra ve {ten: {path, time_col, event_col, patient_col, tier}} cho moi *.csv trong thu muc du lieu."""
    d = resolve_dir(data_dir)
    cfg = {}
    conf_path = os.path.join(d, "datasets.json")
    if os.path.exists(conf_path):
        with open(conf_path, encoding="utf-8") as f:
            cfg = json.load(f)
    found = {}
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(".csv"):
                name = fn[:-4]
                found[name] = {**DEFAULTS, **cfg.get(name, {}), "path": os.path.join(d, fn)}
    return found


def choose(name: str | None, data_dir: str | None = None) -> tuple[str, dict | None]:
    """Tra ve (ten, cau_hinh). cau_hinh = None nghia la dung du lieu gia lap."""
    avail = discover(data_dir)
    if name is None:
        if not sys.stdin.isatty():
            return SYNTHETIC, None
        names = list(avail)
        print("Chon bo du lieu:")
        print(f"  0) {SYNTHETIC}  (du lieu gia lap, de thu code)")
        for i, n in enumerate(names, 1):
            print(f"  {i}) {n}")
        if not names:
            print(f"  (chua co file .csv nao trong {resolve_dir(data_dir)})")
        while True:
            s = input("Nhap so: ").strip()
            if s.isdigit() and 0 <= int(s) <= len(names):
                name = SYNTHETIC if s == "0" else names[int(s) - 1]
                break
            print("Lua chon khong hop le.")
    if name == SYNTHETIC:
        return SYNTHETIC, None
    key = name[:-4] if name.lower().endswith(".csv") else name
    if key not in avail:
        opts = ", ".join([SYNTHETIC] + list(avail))
        raise SystemExit(f"Khong tim thay '{name}' trong {resolve_dir(data_dir)}. Cac lua chon: {opts}")
    return key, avail[key]


def list_datasets(data_dir: str | None = None) -> None:
    avail = discover(data_dir)
    print(f"Thu muc du lieu: {resolve_dir(data_dir)}")
    print(f"- {SYNTHETIC}: du lieu gia lap")
    for n, c in avail.items():
        print(f"- {n}: {os.path.basename(c['path'])} (time={c['time_col']}, event={c['event_col']}, tier={c['tier']})")
    if not avail:
        print("(chua co file .csv trong thu muc nay)")
