"""Loads the trained artifacts once and serves predictions + explanations."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from ml.explainability.shap_explainer import URLExplainer
from ml.features.url_features import extract_features, extract_features_df
from ml.models.cnn import CharTokenizer, URLCharCNN

ART = Path(os.getenv("PHISHGUARD_ARTIFACTS", "artifacts"))
THRESHOLD = float(os.getenv("PHISHGUARD_THRESHOLD", "0.5"))
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


def risk_level(p: float) -> str:
    return "high" if p >= 0.8 else "low" if p <= 0.2 else "uncertain"


class PredictionService:
    def __init__(self):
        torch.set_num_threads(int(os.getenv("PHISHGUARD_THREADS", "1")))
        self.tok = CharTokenizer.load(ART / "cnn_vocab.json")
        ck = torch.load(ART / "cnn.pt", map_location="cpu", weights_only=False)
        self.cnn = URLCharCNN(ck["vocab_size"]); self.cnn.load_state_dict(ck["state_dict"]); self.cnn.eval()
        self.explainer = URLExplainer(ART)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def normalize(url: str) -> tuple[str, list[str]]:
        notes = []
        if not _SCHEME.match(url):
            url = "https://" + url
            notes.append("No scheme given, so https:// was assumed. The models are sensitive to the scheme.")
        return url, notes

    def _scores(self, urls: list[str]):
        p_cnn = self.cnn.predict_proba(self.tok.encode(urls))
        X = extract_features_df(urls)
        p_lgb = self.explainer.predict_proba(X)
        return p_cnn, p_lgb, X

    # ------------------------------------------------------------------- public
    def predict(self, url: str, explain: bool = True) -> dict:
        """Verdict = LightGBM (explainable, best held-out F1). Char-CNN is the second opinion."""
        norm, notes = self.normalize(url)
        p_cnn, p_lgb, _ = self._scores([norm])
        p, q = float(p_lgb[0]), float(p_cnn[0])            # p: verdict model, q: second opinion
        feats = extract_features(norm)
        agree = (p >= THRESHOLD) == (q >= THRESHOLD)
        if not agree:
            notes.append("The two models disagree, so treat this result as uncertain.")
        if p >= THRESHOLD and feats["path_length"] > 1 and not feats["has_ip_address"] and not feats["suspicious_file_extension"]:
            notes.append("Heads up: the training data has almost no legitimate URLs with long paths, so legitimate "
                         "deep links are often flagged. Judge the domain itself as well.")
        level = "uncertain" if not agree else risk_level(p)
        return {
            "url": url, "normalized_url": norm,
            "verdict": "malicious" if p >= THRESHOLD else "legitimate",
            "probability": p, "risk_level": level,
            "models": {"cnn": q, "lightgbm": p, "agree": agree},
            "features": {k: (int(v) if float(v).is_integer() else round(float(v), 3)) for k, v in feats.items()},
            "explanation": self.explainer.explain(norm) if explain else None,
            "notes": notes,
        }

    def predict_batch(self, urls: list[str]) -> dict:
        norms = [self.normalize(u)[0] for u in urls]
        p_cnn, p_lgb, _ = self._scores(norms)
        rows = []
        for u, p, q in zip(urls, p_lgb, p_cnn):
            p, q = float(p), float(q); agree = (p >= THRESHOLD) == (q >= THRESHOLD)
            rows.append({"url": u, "verdict": "malicious" if p >= THRESHOLD else "legitimate", "probability": p,
                         "cnn_probability": q, "risk_level": "uncertain" if not agree else risk_level(p)})
        return {"count": len(rows), "malicious": sum(r["verdict"] == "malicious" for r in rows), "results": rows}

    def model_info(self) -> dict:
        n_params = sum(p.numel() for p in self.cnn.parameters())
        return {"verdict_model": "LightGBM", "explain_model": "SHAP (TreeExplainer)", "second_opinion_model": "Char-CNN", "cnn_parameters": n_params,
                "decision_threshold": THRESHOLD, "max_url_chars": self.tok.max_len,
                "vocab_size": self.tok.vocab_size, "positive_class": "malicious"}


_service: PredictionService | None = None


def get_service() -> PredictionService:
    global _service
    if _service is None:
        _service = PredictionService()
    return _service


def load_metrics() -> dict:
    """Combine saved evaluation artifacts for the dashboard."""
    out = {"models": []}
    res = {}
    for f in ("classical_results.json", "cnn_results.json"):
        p = ART / f
        if p.exists():
            res.update(json.loads(p.read_text()))
    comp = Path(os.getenv("PHISHGUARD_DOCS", "docs")) / "model_comparison.csv"
    ci = {}
    if comp.exists():
        import pandas as pd
        for r in pd.read_csv(comp).to_dict("records"):
            ci[(r["model"], r["view"])] = r
    for name, v in res.items():
        entry = {"name": name}
        for view in ("full", "shortcut_breakers"):
            m = v["test"][view]
            c = ci.get((name, view), {})
            entry[view] = {k: m[k] for k in ("n", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn")}
            entry[view].update({"f1_lo": c.get("f1_lo"), "f1_hi": c.get("f1_hi")})
        out["models"].append(entry)
    return out
