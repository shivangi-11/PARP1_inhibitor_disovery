"""Step 4 - Hard-voting ensemble of tuned models.

Needs the outputs of 02_feature_selection.py and 03_tuning.py.
Optionally predicts on an external screening library (e.g. Maybridge).

Usage:
    python 04_voting.py --data_dir random_stratified/ap
    python 04_voting.py --data_dir scaffold_disjoint/ap --screen_file maybridge.csv
    python 04_voting.py --data_dir random_stratified/ap --models SVM ANN XGB KNN RF
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay)

from common import get_args, out_dir, load_data, compute_metrics

DEFAULT_MODELS = ["SVM", "ANN", "XGB", "KNN", "RF"]
METRICS = ["Accuracy", "Balanced_Accuracy", "Precision", "Sensitivity",
           "Specificity", "F1", "MCC"]


def extra_args(p):
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help="Tuned models to include in the vote")
    p.add_argument("--screen_file", default=None,
                   help="Optional CSV of molecules to predict (same feature columns)")


def hard_vote(preds, probs):
    """preds: {name: (n,) labels}; probs: {name: (n,2)}. Returns labels, confidence."""
    P = np.array(list(preds.values())).T
    vote = np.apply_along_axis(lambda r: np.bincount(r).argmax(), 1, P)
    conf = np.mean([probs[n][np.arange(len(vote)), vote] for n in preds], axis=0)
    return vote, conf


def main():
    args = get_args("Hard-voting ensemble", extra_args)
    fs_dir = out_dir(args, "02_feature_selection")
    tune_dir = out_dir(args, "03_tuning")
    out = out_dir(args, "04_voting")
    data = load_data(args)

    models, feats = {}, {}
    for name in args.models:
        models[name] = joblib.load(tune_dir / f"{name}_tuned_model.joblib")
        feats[name] = pd.read_csv(fs_dir / f"selected_features_{name}_Boruta_RFECV.csv")["Feature"].tolist()

    # Predictions for val / test (+ optional screening set)
    datasets = {k: data[k] for k in ("val", "test")}
    if args.screen_file:
        screen = pd.read_csv(args.screen_file)
        datasets["screen"] = (screen, None)

    all_metrics = []
    for ds, (X, y) in datasets.items():
        preds, probs = {}, {}
        for name, model in models.items():
            Xm = X[feats[name]]
            preds[name] = model.predict(Xm)
            probs[name] = model.predict_proba(Xm)
        vote, conf = hard_vote(preds, probs)

        if y is None:  # screening library: save predictions only
            res = X.copy()
            res["Vote"], res["Confidence"] = vote, conf
            res.to_csv(out / f"{ds}_predictions.csv", index=False)
            continue

        for name in models:
            all_metrics.append({"Dataset": ds, "Model": name, **compute_metrics(y, preds[name])})
        all_metrics.append({"Dataset": ds, "Model": "Ensemble", **compute_metrics(y, vote)})
        pd.DataFrame({"activity": y.values, "Vote": vote, "Confidence": conf}) \
            .to_csv(out / f"{ds}_ensemble_predictions.csv", index=False)

    metrics_df = pd.DataFrame(all_metrics).round(3)
    metrics_df.to_csv(out / "comparison_metrics.csv", index=False)
    print(metrics_df[metrics_df.Dataset == "test"].to_string(index=False))

    # ---- Plots on the test set ----
    X_test, y_test = data["test"]
    plt.figure(figsize=(7, 6))
    for name, model in models.items():
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test[feats[name]])[:, 1])
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC - top models (test)"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(out / "roc_top_models.png", dpi=300); plt.close()

    plt.figure(figsize=(7, 6))
    for name, model in models.items():
        prob = model.predict_proba(X_test[feats[name]])[:, 1]
        p, r, _ = precision_recall_curve(y_test, prob)
        plt.plot(r, p, lw=2, label=f"{name} (AP={average_precision_score(y_test, prob):.2f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall - top models (test)"); plt.legend(loc="lower left"); plt.tight_layout()
    plt.savefig(out / "pr_top_models.png", dpi=300); plt.close()

    plt.figure(figsize=(6, 6))
    for name, model in models.items():
        true_p, pred_p = calibration_curve(y_test, model.predict_proba(X_test[feats[name]])[:, 1], n_bins=10)
        plt.plot(pred_p, true_p, marker="o", label=name)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Predicted probability"); plt.ylabel("True probability")
    plt.title("Calibration curves"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "calibration_top_models.png", dpi=300); plt.close()

    n_cols = 3
    n_rows = int(np.ceil(len(models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows), squeeze=False)
    for ax, (name, model) in zip(axes.flat, models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test[feats[name]]))
        ConfusionMatrixDisplay(cm).plot(cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(name)
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    plt.suptitle("Confusion matrices (test)"); plt.tight_layout()
    plt.savefig(out / "confusion_matrices_top_models.png", dpi=300); plt.close()

    heat = metrics_df[metrics_df.Dataset == "test"].set_index("Model")[METRICS]
    plt.figure(figsize=(10, 6))
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="magma", linewidths=0.5)
    plt.title("Model comparison (test)"); plt.tight_layout()
    plt.savefig(out / "model_comparison_heatmap_test.png", dpi=300); plt.close()

    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
