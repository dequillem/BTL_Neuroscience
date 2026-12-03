"""
random_forest.py - Random Forest du doan "chuyen sang AD trong H thang".

Chay:  python random_forest.py
       python random_forest.py --data synthetic --horizon 12 24 36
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
