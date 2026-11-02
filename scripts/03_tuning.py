"""Step 3 - Hyperparameter tuning (RandomizedSearchCV) on the selected features.

Needs the output of 02_feature_selection.py.

Usage:
    python 03_tuning.py --data_dir random_stratified/ap
    python 03_tuning.py --data_dir scaffold_disjoint/ap
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             average_precision_score, confusion_matrix)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from common import SEED, get_args, out_dir, load_data, evaluate

_trees = {"n_estimators": randint(50, 150), "max_depth": [None, 10, 20],
          "min_samples_split": randint(2, 10), "min_samples_leaf": randint(1, 5),
          "max_features": ["sqrt", "log2"]}
_boost = {"n_estimators": randint(50, 150), "max_depth": randint(3, 8),
          "learning_rate": uniform(0.01, 0.3), "subsample": uniform(0.7, 0.3),
          "reg_alpha": uniform(0, 1), "reg_lambda": uniform(0, 1)}

SEARCH = {
    "RF": (RandomForestClassifier(random_state=SEED), _trees),
    "EXT": (ExtraTreesClassifier(random_state=SEED), _trees),
    "SVM": (SVC(probability=True, random_state=SEED),
            {"C": uniform(0.1, 10), "kernel": ["rbf", "linear"],
             "gamma": ["scale", "auto", 0.01, 0.1]}),
    "KNN": (KNeighborsClassifier(),
            {"n_neighbors": randint(3, 10), "weights": ["uniform", "distance"],
             "metric": ["euclidean", "manhattan"]}),
    "ANN": (MLPClassifier(max_iter=500, early_stopping=True, random_state=SEED),
            {"hidden_layer_sizes": [(50,), (100,), (50, 50)],
             "alpha": uniform(0.0001, 0.1), "learning_rate": ["constant", "adaptive"]}),
    "XGB": (xgb.XGBClassifier(random_state=SEED), _boost),
    "LGBM": (lgb.LGBMClassifier(random_state=SEED, verbose=-1), _boost),
}


def make_plots(out, name, model, X_train, y_train, y_test, pred, prob, cv):
    """ROC, PR, learning curve and confusion matrix for one model."""
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC (test) - {name}"); plt.legend(); plt.tight_layout()
    plt.savefig(out / f"roc_{name}.png", dpi=300); plt.close()

    p, r, _ = precision_recall_curve(y_test, prob)
    plt.figure(figsize=(6, 5))
    plt.plot(r, p, label=f"{name} (AP={average_precision_score(y_test, prob):.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall (test) - {name}"); plt.legend(); plt.tight_layout()
    plt.savefig(out / f"pr_{name}.png", dpi=300); plt.close()

    sizes, tr, va = learning_curve(model, X_train, y_train, cv=cv, scoring="roc_auc",
                                   n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5))
    plt.figure(figsize=(6, 5))
    plt.plot(sizes, tr.mean(1), label="Train AUC")
    plt.plot(sizes, va.mean(1), label="CV AUC")
    plt.fill_between(sizes, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.1)
    plt.xlabel("Training examples"); plt.ylabel("AUC")
    plt.title(f"Learning curve - {name}"); plt.legend(); plt.tight_layout()
    plt.savefig(out / f"learning_curve_{name}.png", dpi=300); plt.close()

    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (test) - {name}")
    plt.tight_layout(); plt.savefig(out / f"confusion_matrix_{name}.png", dpi=300); plt.close()


def main():
    args = get_args("Hyperparameter tuning")
    fs_dir = out_dir(args, "02_feature_selection")
    out = out_dir(args, "03_tuning")
    data = load_data(args)
    (X_train_all, y_train), (X_val_all, y_val), (X_test_all, y_test) = \
        data["train"], data["val"], data["test"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    summary, roc_data = [], {}
    for name, (model, param_dist) in SEARCH.items():
        feat_file = fs_dir / f"selected_features_{name}_Boruta_RFECV.csv"
        if not feat_file.exists():
            print(f"{name}: {feat_file} missing - run 02_feature_selection.py first. Skipping.")
            continue
        feats = pd.read_csv(feat_file)["Feature"].tolist()
        X_train, X_val, X_test = X_train_all[feats], X_val_all[feats], X_test_all[feats]

        print(f"\n=== Tuning {name} ({len(feats)} features) ===")
        search = RandomizedSearchCV(model, param_dist, n_iter=20, cv=cv, scoring="roc_auc",
                                    n_jobs=-1, random_state=SEED, verbose=1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        joblib.dump(best, out / f"{name}_tuned_model.joblib", compress=3)
        pd.DataFrame([search.best_params_]).to_csv(out / f"{name}_best_params.csv", index=False)

        m_train, _, _ = evaluate(best, X_train, y_train)
        m_val, _, _ = evaluate(best, X_val, y_val)
        m_test, test_pred, test_prob = evaluate(best, X_test, y_test)
        print(f"  val MCC={m_val['MCC']:.3f} AUC={m_val['AUC']:.3f} | "
              f"test MCC={m_test['MCC']:.3f} AUC={m_test['AUC']:.3f}")

        summary.append({"Model": name,
                        **{f"Train_{k}": v for k, v in m_train.items()},
                        **{f"Val_{k}": v for k, v in m_val.items()},
                        **{f"Test_{k}": v for k, v in m_test.items()},
                        "AUC_Gap_Train_minus_Val": m_train["AUC"] - m_val["AUC"],
                        "Specificity_Gap_Train_minus_Val": m_train["Specificity"] - m_val["Specificity"]})
        pd.DataFrame({"pred": test_pred, "prob": test_prob}).to_csv(
            out / f"{name}_test_pred_prob.csv", index=False)
        roc_data[name] = test_prob
        make_plots(out, name, best, X_train, y_train, y_test, test_pred, test_prob, cv)

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "summary_metrics.csv", index=False)
    summary_df.sort_values("Test_MCC", ascending=False)[["Model", "Test_MCC"]] \
        .head(3).to_csv(out / "top_3_models_by_test_mcc.csv", index=False)

    plt.figure(figsize=(9, 7))
    for name, prob in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC (test) - tuned models"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(out / "combined_roc.png", dpi=300); plt.close()
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
