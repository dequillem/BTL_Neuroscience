"""
run_all.py - chay ca 3 mo hinh phan loai (Logistic Regression, Random Forest, MLP) tren cung du lieu,
cung moc H va cung cach chia, xuat bang so sanh.
"""
import argparse

from common import add_common_args, run
from logistic_regression import NAME as LR_NAME, LogisticModel
from mlp_model import NAME as MLP_NAME, MLPClassifier
from random_forest import NAME as RF_NAME, RandomForestModel

if __name__ == "__main__":
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    run(a, {
        LR_NAME: lambda s: LogisticModel(seed=s),
        RF_NAME: lambda s: RandomForestModel(seed=s),
        MLP_NAME: lambda s: MLPClassifier(seed=s),
    }, title="classification")
