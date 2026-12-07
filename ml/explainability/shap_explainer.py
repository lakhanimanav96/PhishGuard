"""SHAP explanations for the LightGBM model (TreeExplainer, log-odds of 'malicious').

* ``URLExplainer.explain(url)`` is used by the API for per-request explanations.
* ``python -m ml.explainability.shap_explainer`` writes global figures to docs/.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features.url_features import FEATURE_NAMES, extract_features_df

warnings.filterwarnings("ignore", message="LightGBM binary classifier")

HUMAN = {
    "url_length": "URL length", "has_ip_address": "Raw IP address in URL", "dot_count": "Number of dots",
    "https_flag": "Uses HTTPS", "url_entropy": "Character randomness (entropy)", "token_count": "Number of URL tokens",
    "subdomain_count": "Number of subdomains", "query_param_count": "Query parameters", "tld_length": "TLD length",
    "path_length": "Path length", "has_hyphen_in_domain": "Hyphen in domain", "number_of_digits": "Number of digits",
    "tld_popularity": "Popular TLD (.com/.org/.net/.edu/.gov)", "suspicious_file_extension": "Executable/archive file extension",
    "domain_name_length": "Domain-name length", "percentage_numeric_chars": "Share of digits (%)",
}


class URLExplainer:
    def __init__(self, artifacts: str | Path = "artifacts"):
        import json

        import lightgbm as lgb
        import shap
        artifacts = Path(artifacts)
        self.model = lgb.Booster(model_file=str(artifacts / "lightgbm_model.txt"))
        self.cols = json.loads((artifacts / "lightgbm_meta.json").read_text())["features"]
        self.explainer = shap.TreeExplainer(self.model)
        ev = self.explainer.expected_value
        self.base = float(np.ravel(ev)[-1])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.cols])

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        sv = self.explainer.shap_values(X[self.cols])
        return np.asarray(sv[-1] if isinstance(sv, list) else sv)

    def explain(self, url: str, top_k: int = 6) -> dict:
        X = extract_features_df([url])
        sv = self.shap_values(X)[0]
        order = np.argsort(-np.abs(sv))[:top_k]
        return {
            "base_value": self.base,
            "factors": [{"feature": self.cols[i], "label": HUMAN.get(self.cols[i], self.cols[i]),
                         "value": float(X.iloc[0][self.cols[i]]), "shap": float(sv[i]),
                         "direction": "malicious" if sv[i] > 0 else "legitimate"} for i in order],
        }


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ml.training.train_classical import load

    docs = Path("docs"); docs.mkdir(exist_ok=True)
    df, X = load(); te = (df.split == "test").to_numpy()
    ex = URLExplainer(); Xt = X.loc[te].reset_index(drop=True); dt = df.loc[te].reset_index(drop=True)
    sv = ex.shap_values(Xt)
    breakers = (dt.has_path != dt.is_malicious).to_numpy()
    groups = {"All test URLs": np.ones(len(dt), bool), "Shortcut-breaker stress set": breakers}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=False)
    rows = []
    for ax, (name, m) in zip(axes, groups.items()):
        imp = pd.Series(np.abs(sv[m]).mean(0), index=ex.cols).sort_values()
        ax.barh([HUMAN[c] for c in imp.index], imp.values, color="#4c72b0")
        ax.set_title(f"{name} (n={int(m.sum())})"); ax.set_xlabel("mean |SHAP| (log-odds)")
        for c, v in imp.items():
            rows.append({"subset": name, "feature": c, "mean_abs_shap": v})
    plt.tight_layout(); plt.savefig(docs / "shap_importance.png", dpi=130, bbox_inches="tight"); plt.close()
    pd.DataFrame(rows).to_csv(docs / "shap_importance.csv", index=False)

    # direction plot: signed SHAP vs feature value for the most important features
    top = pd.Series(np.abs(sv).mean(0), index=ex.cols).sort_values(ascending=False).index[:4]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, c in zip(axes, top):
        j = ex.cols.index(c); ax.scatter(Xt[c], sv[:, j], s=4, alpha=.25, c=np.where(dt.is_malicious == 1, "#c44e52", "#55a868"))
        ax.axhline(0, c="k", lw=.6); ax.set_title(HUMAN[c], fontsize=9); ax.set_xlabel("feature value"); ax.set_ylabel("SHAP")
    plt.tight_layout(); plt.savefig(docs / "shap_dependence.png", dpi=130, bbox_inches="tight"); plt.close()
    print(pd.DataFrame(rows).pivot(index="feature", columns="subset", values="mean_abs_shap").round(3).sort_values("All test URLs", ascending=False).to_string())


if __name__ == "__main__":
    main()
