"""
synthetic_data.py - du lieu gia lap giong ADNI (MCI -> AD) de debug code.

KHONG phai du lieu that. Muc dich: kiem tra pipeline chay dung truoc khi
dung ADNI that (chay cuc bo).

Mo hinh sinh: hazard Weibull, log-hazard = linear + phi tuyen tinh.
Thoi gian duoc lam tron len lich kham (6/12/24/... thang) -> nhieu thoi gian trung nhau.
Kiem duyet: theo doi toi da `max_follow` thang + roi bo ngau nhien.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VISITS = np.array([6, 12, 18, 24, 36, 48, 60, 72])


def make_synthetic_adni(n=800, seed=0, nonlinear=True, max_follow=72, censor_scale=90.0):
    rng = np.random.default_rng(seed)
    age = rng.normal(73, 7, n)
    sex = rng.integers(0, 2, n)
    edu = np.clip(rng.normal(16, 2.8, n), 6, 20)
    apoe4 = rng.choice([0, 1, 2], n, p=[0.5, 0.40, 0.10])
    mmse = np.clip(rng.normal(27.5, 1.8, n) - 0.03 * (age - 73), 20, 30)
    adas13 = np.clip(rng.normal(18, 6, n) - 1.5 * (mmse - 27.5), 3, 50)
    faq = np.clip(rng.gamma(1.5, 2.0, n), 0, 30)
    hippo = rng.normal(3200, 450, n) - 15 * (age - 73) - 100 * apoe4
    ventr = rng.normal(40000, 15000, n) + 400 * (age - 73)
    abeta = np.clip(rng.normal(1000, 350, n) - 150 * apoe4, 200, 1700)
    ptau = np.clip(rng.normal(25, 10, n) + 4 * apoe4, 5, 90)

    z = lambda v: (v - v.mean()) / v.std()
    lin = (0.35 * z(adas13) - 0.30 * z(mmse) + 0.30 * z(faq) - 0.35 * z(hippo)
           + 0.40 * apoe4 + 0.25 * z(ptau) - 0.15 * z(abeta) + 0.10 * z(age))
    if nonlinear:
        lin += 0.25 * z(adas13) * z(faq) + 0.2 * (z(hippo) < -1)  # tuong tac + nguong
    lin = lin - lin.mean()

    # Weibull: S(t|x) = exp(-(t/scale)^k * exp(lin)), k > 1 (nguy co tang theo thoi gian)
    k, scale = 1.4, 60.0
    u = rng.uniform(size=n)
    t_event = scale * (-np.log(u) / np.exp(lin)) ** (1.0 / k)
    t_cens = np.minimum(rng.exponential(censor_scale, n), max_follow)
    t_true = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(int)
    # lam tron len lich kham (ghi nhan o lan kham ke tiep)
    idx = np.searchsorted(VISITS, t_true, side="left").clip(0, len(VISITS) - 1)
    time = VISITS[idx].astype(float)

    df = pd.DataFrame(dict(
        AGE=age, SEX=sex, EDU=edu, APOE4=apoe4, MMSE=mmse, ADAS13=adas13, FAQ=faq,
        HIPPO=hippo, VENTRICLES=ventr, ABETA=abeta, PTAU=ptau, time=time, event=event,
    ))
    # gia lap du lieu thieu (CSF thieu nhieu nhat, giong ADNI)
    for col, p in [("ABETA", 0.35), ("PTAU", 0.35), ("HIPPO", 0.15), ("VENTRICLES", 0.15), ("FAQ", 0.05)]:
        df.loc[rng.uniform(size=n) < p, col] = np.nan
    return df


TIERS = {
    "A": ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ"],
    "A+B": ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ", "HIPPO", "VENTRICLES"],
    "A+B+C": ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ", "HIPPO", "VENTRICLES",
              "APOE4", "ABETA", "PTAU"],
}

if __name__ == "__main__":
    d = make_synthetic_adni()
    print(d.describe().T[["count", "mean", "std"]])
    print("event rate:", d.event.mean(), " unique times:", sorted(d.time.unique()))
