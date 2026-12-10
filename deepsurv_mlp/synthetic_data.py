"""
synthetic_data.py - du lieu GIA LAP giong ADNI (MCI -> AD) de debug code.
KHONG phai du lieu that: ket qua tren no khong co y nghia lam sang.

- make_synthetic_adni(n, seed): bang 1 dong / benh nhan gom cot AGE, SEX, EDU, APOE4, MMSE, ADAS13,
  FAQ, HIPPO, VENTRICLES, ABETA, PTAU, cong voi time (thang) va event (1 = chuyen sang AD).
  Mot so cot bi khuyet ngau nhien (CSF thieu nhieu nhat) de thu buoc xu ly du lieu thieu.
- Mo hinh sinh: thoi gian chuyen doi theo Weibull, log-hazard = to hop tuyen tinh + tuong tac/nguong
  phi tuyen. Thoi gian duoc lam tron len lich kham (6/12/18/24/36/48/60/72 thang) -> nhieu thoi gian trung.
  Kiem duyet: roi bo ngau nhien (phan phoi mu) va theo doi toi da max_follow = 72 thang.
- TIERS: 3 nhom dac trung  A (nhan khau hoc + diem nhan thuc: AGE, SEX, EDU, MMSE, ADAS13, FAQ),
  A+B (them the tich MRI: HIPPO, VENTRICLES), A+B+C (them APOE4, ABETA, PTAU).
  Ten cot la GIA DINH theo tri nho, can doi chieu voi file ADNI that
  (hoac liet ke cot thuc te bang "features" trong datasets.json).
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
