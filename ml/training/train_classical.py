"""Pipeline A: Logistic Regression / Random Forest / LightGBM on the same domain-grouped split."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml.evaluation.evaluate import metrics_at, pick_threshold
from ml.features.url_features import FEATURE_NAMES, extract_features_df

SPLIT = Path("data/processed/split.csv")
FEAT_CACHE = Path("data/processed/features.csv")
ART = Path("artifacts"); ART.mkdir(exist_ok=True)
SHORTCUT = ["has_ip_address", "https_flag", "path_length", "suspicious_file_extension", "tld_popularity"]
SEED = 42


def load():
    df = pd.read_csv(SPLIT)
    if FEAT_CACHE.exists():
        X = pd.read_csv(FEAT_CACHE)
    else:
        X = extract_features_df(df["url"]); X.to_csv(FEAT_CACHE, index=False)
    return df, X


def models():
    return {
        "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), FEATURE_NAMES),
        "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, class_weight="balanced", random_state=SEED), FEATURE_NAMES),
        "LightGBM": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1), FEATURE_NAMES),
        # ablation: remove the 5 features that act as dataset shortcuts
        "LightGBM (no shortcut feats)": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1), [f for f in FEATURE_NAMES if f not in SHORTCUT]),
        # trivial reference
        "Baseline: depth-1 tree": (DecisionTreeClassifier(max_depth=1, random_state=SEED), FEATURE_NAMES),
    }


def main():
    df, X = load()
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    y = df["is_malicious"]
    views = {
        "full": np.ones(te.sum(), bool),
        "no_raw_ip": (X.loc[te, "has_ip_address"] == 0).to_numpy(),
        "shortcut_breakers": (df.loc[te, "has_path"] != y[te]).to_numpy(),
    }
    results, preds = {}, df.loc[te, ["url", "is_malicious"]].copy()
    for name, (model, cols) in models().items():
        model.fit(X.loc[tr, cols], y[tr])
        p_va, p_te = model.predict_proba(X.loc[va, cols])[:, 1], model.predict_proba(X.loc[te, cols])[:, 1]
        thr = pick_threshold(y[va], p_va, 0.99)
        results[name] = {
            "val_pr_auc": metrics_at(y[va], p_va)["pr_auc"],
            "tuned_threshold": thr,
            "test": {v: metrics_at(y[te][m], p_te[m]) for v, m in views.items()},
            "test_tuned": {v: metrics_at(y[te][m], p_te[m], thr) for v, m in views.items()},
        }
        preds[name] = p_te
        if name == "LightGBM":   # portable export for the API (no pickle / version coupling)
            model.booster_.save_model(str(ART / "lightgbm_model.txt"))
            json.dump({"features": cols, "threshold": thr}, open(ART / "lightgbm_meta.json", "w"))
        joblib.dump({"model": model, "features": cols, "threshold": thr}, ART / f"{name.split(' (')[0].split(':')[0].lower().replace(' ', '_')}{'_noshortcut' if 'no shortcut' in name else ''}.joblib")
        t = results[name]["test"]
        print(f"{name:30s} full F1={t['full']['f1']:.4f} AUC={t['full']['roc_auc']:.4f} | "
              f"breakers F1={t['shortcut_breakers']['f1']:.3f} AUC={t['shortcut_breakers']['roc_auc']:.3f}")
    preds.to_csv("artifacts/test_predictions_classical.csv", index=False)
    json.dump(results, open("artifacts/classical_results.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
