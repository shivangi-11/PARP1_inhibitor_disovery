"""Step 2 - Feature selection (Boruta -> RFECV) and re-evaluation.

Boruta is run once (it uses its own RandomForest, so it is identical for every
classifier); RFECV is then run per classifier on the Boruta-confirmed features.

Usage:
    python 02_feature_selection.py --data_dir random_stratified/ap
    python 02_feature_selection.py --data_dir scaffold_disjoint/ap
"""
import joblib
import pandas as pd
from boruta import BorutaPy
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

from common import SEED, get_args, out_dir, load_data, get_classifiers, evaluate

# Models that expose feature_importances_ can drive RFECV directly;
# the others (SVM, KNN, ANN) use a small RandomForest as a proxy.
NATIVE_IMPORTANCE = {"RF", "EXT", "XGB", "LGBM"}


def run_boruta(X, y):
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    boruta = BorutaPy(rf, n_estimators="auto", max_iter=100, random_state=SEED, verbose=0)
    boruta.fit(X.values, y.values)
    feats = X.columns[boruta.support_].tolist()
    return feats if feats else X.columns.tolist()  # fall back to all features


def run_rfecv(name, model, X, y):
    estimator = clone(model) if name in NATIVE_IMPORTANCE else \
        RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=-1)
    rfecv = RFECV(estimator, step=0.1, scoring="matthews_corrcoef", n_jobs=-1,
                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
    rfecv.fit(X, y)
    return X.columns[rfecv.support_].tolist()


def main():
    args = get_args("Feature selection: Boruta + RFECV")
    out = out_dir(args, "02_feature_selection")
    data = load_data(args)
    X_train, y_train = data["train"]

    print("Running Boruta...")
    boruta_feats = run_boruta(X_train, y_train)
    print(f"Boruta kept {len(boruta_feats)} / {X_train.shape[1]} features")
    pd.DataFrame({"Feature": boruta_feats}).to_csv(out / "selected_features_Boruta.csv", index=False)

    rows = []
    for name, model in get_classifiers().items():
        print(f"\n{name}: RFECV...")
        try:
            feats = run_rfecv(name, model, X_train[boruta_feats], y_train)
        except Exception as e:
            print(f"  RFECV failed ({e}); using Boruta features")
            feats = boruta_feats
        print(f"  {len(feats)} features selected")
        pd.DataFrame({"Feature": feats}).to_csv(
            out / f"selected_features_{name}_Boruta_RFECV.csv", index=False)

        for feature_set, cols in [("Full", X_train.columns.tolist()),
                                  ("Boruta+RFECV", feats)]:
            m_ = clone(model).fit(X_train[cols], y_train)
            joblib.dump(m_, out / f"model_{name}_{feature_set}.joblib")
            for split, (X, y) in data.items():
                metrics, _, _ = evaluate(m_, X[cols], y)
                rows.append({"Classifier": name, "Feature_Set": feature_set,
                             "Split": split, **metrics})
            val = [r for r in rows if r["Classifier"] == name
                   and r["Feature_Set"] == feature_set and r["Split"] == "val"][0]
            print(f"  {feature_set:13s} val MCC={val['MCC']:.3f}  AUC={val['AUC']:.3f}")

    pd.DataFrame(rows).to_csv(out / "performance_after_fs.csv", index=False)
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
