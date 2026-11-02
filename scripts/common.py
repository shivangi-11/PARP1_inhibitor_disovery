"""Shared helpers used by all scripts."""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

ID_COLS = ["Name", "smiles", "activity"]
LABELS = ["RF", "EXT", "SVM", "KNN", "ANN", "XGB", "LGBM"]


def get_args(description, extra=None):
    """Common CLI. --data_dir is the folder that holds the three CSV files
    (e.g. random_stratified/ap). Results go to <data_dir>/results/ by default."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data_dir", required=True,
                   help="Folder with train/val/test _data_final.csv "
                        "(e.g. random_stratified/ap)")
    p.add_argument("--out_dir", default=None,
                   help="Where to write results (default: <data_dir>/results)")
    if extra:
        extra(p)
    return p.parse_args()


def out_dir(args, step):
    base = Path(args.out_dir) if args.out_dir else Path(args.data_dir) / "results"
    d = base / step
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find(folder, names):
    for n in names:
        if (folder / n).exists():
            return folder / n
    raise FileNotFoundError(f"None of {names} found in {folder}")


def load_data(args):
    """Return dict: name -> (X, y) for train / val / test (same column order)."""
    folder = Path(args.data_dir)
    frames = {
        "train": pd.read_csv(_find(folder, ["training_data_final.csv", "train_data_final.csv"])),
        "val": pd.read_csv(_find(folder, ["val_data_final.csv"])),
        "test": pd.read_csv(_find(folder, ["test_data_final.csv"])),
    }
    cols = frames["train"].drop(columns=ID_COLS, errors="ignore").columns
    return {k: (df[cols], df["activity"]) for k, df in frames.items()}


def get_classifiers():
    """Fresh, untuned classifiers."""
    return {
        "RF": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "EXT": ExtraTreesClassifier(random_state=SEED, n_jobs=-1),
        "SVM": SVC(probability=True, random_state=SEED),
        "KNN": KNeighborsClassifier(n_jobs=-1),
        "ANN": MLPClassifier(random_state=SEED),
        "XGB": xgb.XGBClassifier(random_state=SEED),
        "LGBM": lgb.LGBMClassifier(random_state=SEED, verbose=-1),
    }


def compute_metrics(y, pred, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {
        "Accuracy": accuracy_score(y, pred),
        "Sensitivity": recall_score(y, pred),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Precision": precision_score(y, pred),
        "F1": f1_score(y, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
    }
    if prob is not None:
        m["AUC"] = roc_auc_score(y, prob)
    return m


def evaluate(model, X, y):
    """Metrics for a fitted model on one dataset."""
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    return compute_metrics(y, pred, prob), pred, prob
