"""
random_forest.py - Random Forest (sklearn) du doan "chuyen sang AD trong H thang".

Tap hop cay quyet dinh, bat duoc quan he phi tuyen va tuong tac giua cac dac trung. Cac tham so chinh:
--n-estimators (so cay), --max-depth, va --min-samples-leaf (so benh nhan toi thieu o moi nut la cua cay;
lon hon = cay don gian hon, bot overfit khi it benh nhan). class_weight="balanced_subsample" bu cho nhan 1
it hon nhan 0.
Dac trung van duoc chuan hoa chung voi cac mo hinh khac (khong anh huong den ket qua cua rung cay).
"""
import argparse

from sklearn.ensemble import RandomForestClassifier

from common import add_common_args, run


class RandomForestModel:
    def __init__(self, seed=0, n_estimators=300, min_samples_leaf=5, max_depth=None):
        # min_samples_leaf lon hon -> cay don gian hon, bot overfit khi it benh nhan
        self.m = RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_depth=max_depth,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed)

    def fit(self, X, y, Xv=None, yv=None):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


NAME = "Random Forest"

if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--min-samples-leaf", type=int, default=5)
    ap.add_argument("--max-depth", type=int, default=None)
    a = ap.parse_args()
    run(a, {NAME: lambda s: RandomForestModel(s, a.n_estimators, a.min_samples_leaf, a.max_depth)},
        title="random_forest")
