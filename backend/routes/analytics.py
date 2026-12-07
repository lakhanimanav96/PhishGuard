import os
from pathlib import Path

import pandas as pd
from fastapi import APIRouter

from backend.services.prediction_service import get_service, load_metrics

router = APIRouter(prefix="/api", tags=["analytics"])
DOCS = Path(os.getenv("PHISHGUARD_DOCS", "docs"))

LIMITATIONS = [
    "Trained on LegitPhish: legitimate URLs are almost all bare homepages, malicious URLs almost all have paths.",
    "A depth-1 decision tree already scores ~99.6% F1 on the full test set, so headline accuracy overstates real-world skill.",
    "The malicious class mixes malware-distribution URLs (raw IPs, ports, binaries) with domain-based phishing.",
    "99% of legitimate training URLs start with 'www.' (0.5% of malicious ones do). A CNN fed the raw URL learned this shortcut, so the served CNN has a leading 'www.' removed.",
    "Legitimate deep links (e.g. video or forum pages) are often over-flagged.",
    "URL-only (lexical) analysis: no page content, WHOIS, certificate or reputation data. Research demo, not a security product.",
]


@router.get("/health")
def health():
    get_service()
    return {"status": "ok"}


@router.get("/model-info")
def model_info():
    return {**get_service().model_info(), "limitations": LIMITATIONS}


@router.get("/metrics")
def metrics():
    return load_metrics()


@router.get("/shap-importance")
def shap_importance():
    p = DOCS / "shap_importance.csv"
    if not p.exists():
        return {"subsets": {}}
    df = pd.read_csv(p)
    return {"subsets": {s: g.sort_values("mean_abs_shap", ascending=False)[["feature", "mean_abs_shap"]].to_dict("records")
                        for s, g in df.groupby("subset")}}
