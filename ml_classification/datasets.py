"""
datasets.py - chon bo du lieu theo TEN thay vi go duong dan day du (dung cho run_all.py va 3 script mo hinh).

Thu muc du lieu duoc chon theo thu tu uu tien:
     --data-dir "D:/adni"
     > bien moi truong ADNI_DATA_DIR  (DEEPSURV_DATA_DIR la ten cu, van dung duoc)
     > data/processed/clinical o goc du an (co .csv)
     > thu muc data/ o goc du an hoac data/ canh code (tuong thich cu, chi nhan neu co .csv).
MOI file .csv trong thu muc do deu hien trong menu, nhung chi file cohort (1 dong / benh nhan, co cot
time va event) moi chay duoc; bang ADNI goc (nhieu dong / benh nhan) se bi bao thieu cot.

Muc nao khong khai bao se dung mac dinh: time_col="time", event_col="event", khong kiem tra patient_col,
tier "A+B+C", khong co "features".
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)  # goc du an: thu muc chua ml_classification/ va Data/
ENV_VARS = ("ADNI_DATA_DIR", "DEEPSURV_DATA_DIR")  # ten sau la ten cu, van dung duoc
DEFAULTS = {"time_col": "time", "event_col": "event", "patient_col": None, "tier": "A+B+C", "features": None}
SYNTHETIC = "synthetic"


def _data_dirs(parent: str) -> list[str]:
    """Cac thu muc con ten 'data' (khong phan biet hoa thuong: Data, data, DATA) trong `parent`."""
    try:
        names = sorted(os.listdir(parent))
    except OSError:
        return []
    return [os.path.join(parent, n) for n in names
            if n.lower() == "data" and os.path.isdir(os.path.join(parent, n))]


def _has_csv(d: str) -> bool:
    return any(f.lower().endswith(".csv") for f in os.listdir(d))


def resolve_dir(data_dir: str | None = None) -> str:
    """Thu tu: --data-dir > bien moi truong > processed/clinical > cac thu muc data/ cu."""
    if data_dir:
        return os.path.abspath(os.path.expanduser(data_dir))
    for var in ENV_VARS:
        if os.environ.get(var):
            return os.path.abspath(os.path.expanduser(os.environ[var]))
    cands = []
    for parent_data in _data_dirs(PROJECT):
        processed_clinical = os.path.join(parent_data, "processed", "clinical")
        if os.path.isdir(processed_clinical):
            cands.append(processed_clinical)
        cands.append(parent_data)
    cands.extend(_data_dirs(HERE))
    for cand in cands:
        if _has_csv(cand):
            return cand
    return cands[0] if cands else os.path.join(PROJECT, "Data")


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
