"""
logistic_regression.py - Logistic Regression (sklearn) du doan "chuyen sang AD trong H thang".

Mo hinh tuyen tinh tren dac trung da chuan hoa, regularization L2 (--C: nho = phat manh hon),
class_weight="balanced" bu cho nhan 1 it hon nhan 0. Dung lam baseline don gian, de dien giai he so.
LogisticModel co fit(X, y, Xv, yv) / predict_proba(X) giong cac mo hinh khac (Xv, yv khong dung o day).
"""
import argparse

from sklearn.linear_model import LogisticRegression

from common import add_common_args, run


class LogisticModel:
    """Boc sklearn de cung giao dien fit / predict_proba voi cac mo hinh khac."""

    def __init__(self, seed=0, C=1.0):
        # class_weight="balanced": bu cho viec nhan 1 it hon nhan 0
        self.m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed)

    def fit(self, X, y, Xv=None, yv=None):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


NAME = "Logistic Regression"

if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--C", type=float, default=1.0, help="nghich dao cuong do regularization (nho = phat manh hon)")
    a = ap.parse_args()
    run(a, {NAME: lambda s: LogisticModel(seed=s, C=a.C)}, title="logistic_regression")
