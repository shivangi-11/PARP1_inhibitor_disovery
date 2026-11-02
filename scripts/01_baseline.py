"""Step 1 - Baseline: default classifiers on all features.

Usage:
    python 01_baseline.py --data_dir random_stratified/ap
    python 01_baseline.py --data_dir scaffold_disjoint/ap
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

from common import get_args, out_dir, load_data, get_classifiers, evaluate


def main():
    args = get_args("Baseline models (all features)")
    out = out_dir(args, "01_baseline")
    data = load_data(args)
    X_train, y_train = data["train"]

    rows, test_prob = [], {}
    for name, model in get_classifiers().items():
        model.fit(X_train, y_train)
        joblib.dump(model, out / f"{name}_baseline.joblib")

        for split, (X, y) in data.items():
            m, _, prob = evaluate(model, X, y)
            rows.append({"Classifier": name, "Split": split, **m})
            if split == "test":
                test_prob[name] = prob

        r = [x for x in rows if x["Classifier"] == name]
        gap = r[0]["AUC"] - r[1]["AUC"]  # train - val
        print(f"{name}: val MCC={r[1]['MCC']:.3f}  test MCC={r[2]['MCC']:.3f}  "
              f"train-val AUC gap={gap:.3f}")

    pd.DataFrame(rows).to_csv(out / "baseline_performance.csv", index=False)

    # ROC + PR curves on the test set
    y_test = data["test"][1]
    for kind in ("roc", "pr"):
        plt.figure(figsize=(8, 6))
        for name, prob in test_prob.items():
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y_test, prob)
                plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
            else:
                p, r_, _ = precision_recall_curve(y_test, prob)
                plt.plot(r_, p, label=f"{name} (AP={average_precision_score(y_test, prob):.3f})")
        if kind == "roc":
            plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
            plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
            plt.title("ROC curves (test)")
        else:
            plt.xlabel("Recall"); plt.ylabel("Precision")
            plt.title("Precision-Recall curves (test)")
        plt.legend(); plt.tight_layout()
        plt.savefig(out / f"{kind}_curves_test.png", dpi=300)
        plt.close()

    print(f"Done. Results in {out}")


if __name__ == "__main__":
    main()
