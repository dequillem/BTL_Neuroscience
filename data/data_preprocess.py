import pandas as pd
import numpy as np

np.set_printoptions(threshold=np.inf)

medhist = pd.read_csv('../data/MEDHIST_29Nov2026.csv')

dd = pd.read_csv('../Quick_Start/DATADIC_29Nov2026.csv')

for tbl in sorted(dd["TBLNAME"].dropna().unique()):
    print(tbl)
