"""
run_all.py - chay ca 3 mo hinh phan loai tren cung du lieu/cung cach chia, xuat bang so sanh.

Chay:  python run_all.py                               # menu chon du lieu, H = 24 thang
       python run_all.py --data synthetic              # du lieu gia lap
       python run_all.py --data clinical_final --horizon 12 24 36
Ket qua: results/classification_results.xlsx + results/figures/ (ROC, confusion matrix)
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
