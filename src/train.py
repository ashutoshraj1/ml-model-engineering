import json, os, argparse
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, balanced_accuracy_score)

TARGET = "y"
LEAKAGE_FEATURES = ["duration"]  # known only after call; excluded from pre-call scoring

def make_pipeline(X, estimator):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", num_pipe, numeric),
                             ("categorical", cat_pipe, categorical)])
    return Pipeline([("preprocess", prep), ("model", estimator)])

def metric_pack(y, prob, pred):
    cm = confusion_matrix(y, pred, labels=[0,1])
    return {
        "average_precision": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "confusion_matrix": {"tn": int(cm[0,0]), "fp": int(cm[0,1]),
                             "fn": int(cm[1,0]), "tp": int(cm[1,1])}
    }

def run_training(data_path="data/bank-full.csv"):
    df = pd.read_csv(data_path, sep=";", keep_default_na=False)
    y = df[TARGET].str.lower().eq("yes").astype(int)
    X = df.drop(columns=[TARGET] + [c for c in LEAKAGE_FEATURES if c in df.columns])
    # Empty strings and "unknown" are valid categories in this dataset; they are not target leakage.
    X = X.replace("", np.nan)
    X_train, X_rem, y_train, y_rem = train_test_split(
        X, y, test_size=.40, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rem, y_rem, test_size=.50, random_state=42, stratify=y_rem)

    baseline = make_pipeline(X_train, DummyClassifier(strategy="prior"))
    baseline.fit(X_train, y_train)
    base_prob = baseline.predict_proba(X_test)[:,1]
    base_pred = (base_prob >= .5).astype(int)

    model = make_pipeline(X_train, LogisticRegression(
        class_weight="balanced", max_iter=2000, solver="liblinear", random_state=42))
    model.fit(X_train, y_train)
    val_prob = model.predict_proba(X_val)[:,1]
    threshold_grid = np.arange(.10, .81, .02)
    threshold = float(max(threshold_grid, key=lambda t: f1_score(y_val, val_prob >= t, zero_division=0)))
    test_prob = model.predict_proba(X_test)[:,1]
    test_pred = (test_prob >= threshold).astype(int)

    os.makedirs("artifacts", exist_ok=True); os.makedirs("reports", exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold, "feature_columns": X.columns.tolist()},
                "artifacts/model.joblib")
    metrics = {
        "dataset": "UCI Bank Marketing bank-full.csv",
        "rows": int(len(df)), "predictor_count": int(X.shape[1]),
        "positive_rate": float(y.mean()),
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "excluded_features": LEAKAGE_FEATURES,
        "threshold_selected_on_validation": threshold,
        "baseline": metric_pack(y_test, base_prob, base_pred),
        "model": metric_pack(y_test, test_prob, test_pred),
        "validation_threshold_selection": "F1 maximization over grid 0.10–0.80; test set not used for threshold selection"
    }
    with open("reports/metrics.json","w") as f: json.dump(metrics, f, indent=2)
    # Save a held-out sample without target for API/batch demonstration.
    X_test.head(20).assign(record_id=range(1, min(20,len(X_test))+1)).to_csv("reports/unseen_sample.csv", index=False)
    return metrics

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data", default="data/bank-full.csv")
    a=p.parse_args(); print(json.dumps(run_training(a.data), indent=2))
