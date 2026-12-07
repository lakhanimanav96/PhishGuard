"""Compare every model on identical test rows, with domain-clustered bootstrap CIs.

Rows from the same registered domain are strongly correlated, so a plain row bootstrap would give
over-confident intervals. We resample *domains* (groups) with replacement instead.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from ml.training.train_classical import load

ART, DOCS = Path("artifacts"), Path("docs"); DOCS.mkdir(exist_ok=True)
MODELS = ["Baseline: depth-1 tree", "Logistic Regression", "Random Forest", "LightGBM",
          "LightGBM (no shortcut feats)", "Char-CNN (raw URL)", "Char-CNN", "Char-CNN (scheme + www stripped)"]
N_BOOT, SEED = 300, 0


def f1_w(y, pred, w):
    tp = (w * ((pred == 1) & (y == 1))).sum(); fp = (w * ((pred == 1) & (y == 0))).sum(); fn = (w * ((pred == 0) & (y == 1))).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


def main():
    df, _ = load(); te = df[df.split == "test"].reset_index(drop=True)
    P = pd.read_csv(ART / "test_predictions_all.csv"); y = te.is_malicious.to_numpy()
    assert (P.is_malicious.to_numpy() == y).all()
    views = {"full": np.ones(len(te), bool), "shortcut_breakers": (te.has_path != te.is_malicious).to_numpy()}
    _, gid = np.unique(te.group, return_inverse=True); G = gid.max() + 1
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G)[gid] for _ in range(N_BOOT)])   # (B, N) row weights
    rows, ci = [], {}
    for m in MODELS:
        p = P[m].to_numpy(); pred = (p >= 0.5).astype(int)
        for v, mask in views.items():
            f1s = np.array([f1_w(y[mask], pred[mask], W[b][mask]) for b in range(N_BOOT)])
            aucs = []
            for b in range(N_BOOT):
                w = W[b][mask]
                if w[y[mask] == 1].sum() > 0 and w[y[mask] == 0].sum() > 0:
                    aucs.append(roc_auc_score(y[mask], p[mask], sample_weight=w))
            ci[(m, v)] = (np.percentile(f1s, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5]))
            rows.append({"model": m, "view": v, "n": int(mask.sum()), "f1": f1_w(y[mask], pred[mask], np.ones(mask.sum())),
                         "f1_lo": ci[(m, v)][0][0], "f1_hi": ci[(m, v)][0][1],
                         "auc": roc_auc_score(y[mask], p[mask]), "auc_lo": ci[(m, v)][1][0], "auc_hi": ci[(m, v)][1][1]})
    T = pd.DataFrame(rows); T.to_csv(DOCS / "model_comparison.csv", index=False)

    # ---- markdown table
    lines = ["| Model | Full F1 [95% CI] | Breakers F1 [95% CI] | Breakers ROC-AUC [95% CI] |", "|---|---|---|---|"]
    for m in MODELS:
        a = T[(T.model == m) & (T.view == "full")].iloc[0]; b = T[(T.model == m) & (T.view == "shortcut_breakers")].iloc[0]
        lines.append(f"| {m} | {a.f1:.4f} [{a.f1_lo:.4f}, {a.f1_hi:.4f}] | {b.f1:.3f} [{b.f1_lo:.2f}, {b.f1_hi:.2f}] | {b.auc:.3f} [{b.auc_lo:.2f}, {b.auc_hi:.2f}] |")
    (DOCS / "results_table.md").write_text("\n".join(lines)); print("\n".join(lines))

    # ---- figure
    short = {"Baseline: depth-1 tree": "Depth-1 tree", "Logistic Regression": "LogReg", "Random Forest": "RF", "LightGBM": "LGBM",
             "LightGBM (no shortcut feats)": "LGBM\nno-shortcut", "Char-CNN (raw URL)": "CNN\nraw URL", "Char-CNN": "CNN\n(www off)", "Char-CNN (scheme + www stripped)": "CNN\nno scheme"}
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    for k, (v, ttl) in enumerate([("full", "Full test set (n=%d)" % views["full"].sum()), ("shortcut_breakers", "Shortcut-breaker stress set (n=%d)" % views["shortcut_breakers"].sum())]):
        s = T[T.view == v].set_index("model").loc[MODELS]
        ax[k].bar(range(len(MODELS)), s.f1, yerr=[s.f1 - s.f1_lo, s.f1_hi - s.f1], capsize=3, color=["#999", "#4c72b0", "#4c72b0", "#4c72b0", "#8fa8d0", "#e0a3a5", "#c44e52", "#d98a8f"])
        ax[k].set_xticks(range(len(MODELS))); ax[k].set_xticklabels([short[m] for m in MODELS], fontsize=8)
        ax[k].set_title(ttl); ax[k].set_ylabel("F1 (malicious = positive)")
        ax[k].set_ylim(0.99 if v == "full" else 0.2, 1.0005 if v == "full" else 1.0)
    fig.suptitle("F1 with 95% domain-clustered bootstrap CIs", y=1.02); plt.tight_layout(); plt.savefig(DOCS / "model_comparison.png", dpi=130, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(5.5, 5)); mk = views["shortcut_breakers"]
    for m in ["Baseline: depth-1 tree", "Random Forest", "LightGBM", "Char-CNN (raw URL)", "Char-CNN", "Char-CNN (scheme + www stripped)"]:
        fpr, tpr, _ = roc_curve(y[mk], P[m].to_numpy()[mk]); ax.plot(fpr, tpr, label=f"{short[m].replace(chr(10), ' ')}")
    ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.legend(fontsize=8)
    ax.set_title("ROC on shortcut-breaker stress set"); plt.savefig(DOCS / "roc_breakers.png", dpi=130, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    main()
