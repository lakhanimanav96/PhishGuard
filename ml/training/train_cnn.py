"""Train the character CNN on the same domain-grouped split and score it with the shared metrics."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ml.evaluation.evaluate import metrics_at, pick_threshold
from ml.models.cnn import CharTokenizer, URLCharCNN
from ml.training.train_classical import load

ART = Path("artifacts")
SEED = 42
# tag -> (display name, strip_scheme, strip_www)
VARIANTS = {
    "cnn_raw": ("Char-CNN (raw URL)", False, False),            # sees 'www.' -> exploits the shortcut
    "cnn": ("Char-CNN", False, True),                            # main model: leading 'www.' removed
    "cnn_noscheme": ("Char-CNN (scheme + www stripped)", True, True),
}


def bucketed_batches(lens: np.ndarray, bs: int, rng: np.random.Generator):
    """Shuffle, sort inside big chunks by length, cut into batches, shuffle batches.
    Keeps batches homogeneous in length so padding (and compute) stays small."""
    idx = rng.permutation(len(lens)); chunk = bs * 50; batches = []
    for i in range(0, len(idx), chunk):
        c = idx[i:i + chunk]; c = c[np.argsort(lens[c], kind="stable")]
        batches += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [batches[k] for k in rng.permutation(len(batches))]


def train_one(name: str, tag: str, strip_scheme: bool, strip_www: bool, epochs: int, patience: int, df, X, views_mask, budget: float = 1e9):
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(max(1, torch.get_num_threads()))
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    y = df["is_malicious"].to_numpy(np.float32)
    tok = CharTokenizer(max_len=200, strip_scheme=strip_scheme, strip_www=strip_www).fit(df.loc[tr, "url"])
    enc = {k: tok.encode(df.loc[m, "url"].tolist()) for k, m in (("tr", tr), ("va", va), ("te", te))}
    ytr, yva = y[tr.to_numpy()], y[va.to_numpy()]
    model = URLCharCNN(tok.vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    xtr, ytr_t = torch.from_numpy(enc["tr"]), torch.from_numpy(ytr)
    lens = (enc["tr"] != 0).sum(1); rng = np.random.default_rng(SEED)
    ckpt = ART / f"{tag}_ckpt.pt"
    best, best_state, bad, hist, start_ep = 1e9, None, 0, [], 1
    if ckpt.exists():                                    # resume after an interrupted run
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        best, best_state, bad, hist, start_ep = c["best"], c["best_state"], c["bad"], c["hist"], c["epoch"] + 1
        rng = np.random.default_rng(SEED + start_ep); print(f"[{name}] resumed at epoch {start_ep}", flush=True)
    t_start = time.time(); finished = False
    for ep in range(start_ep, epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for idx in bucketed_batches(lens, 256, rng):
            idx_t = torch.from_numpy(idx); xb = xtr[idx_t][:, : max(int(lens[idx].max()), 1)]
            opt.zero_grad(); loss = loss_fn(model(xb), ytr_t[idx_t]); loss.backward(); opt.step()
            run += loss.item() * len(idx)
        p_va = model.predict_proba(enc["va"])
        vloss = float(-np.mean(yva * np.log(p_va + 1e-7) + (1 - yva) * np.log(1 - p_va + 1e-7)))
        hist.append({"epoch": ep, "train_loss": run / len(xtr), "val_loss": vloss, "sec": time.time() - t0})
        print(f"[{name}] epoch {ep:2d} train {run/len(xtr):.4f} val {vloss:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vloss < best - 1e-4:
            best, bad = vloss, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best, "best_state": best_state,
                    "bad": bad, "hist": hist, "epoch": ep}, ckpt)
        if bad >= patience or ep == epochs:
            finished = True; break
        if time.time() - t_start + (time.time() - t0) > budget:     # not enough time for another epoch
            print(f"[{name}] time budget reached -> re-run the same command to resume", flush=True); return None, None
    model.load_state_dict(best_state)
    p_va, p_te = model.predict_proba(enc["va"]), model.predict_proba(enc["te"])
    thr = pick_threshold(yva, p_va, 0.99)
    yte = y[te.to_numpy()]
    res = {"val_pr_auc": metrics_at(yva, p_va)["pr_auc"], "tuned_threshold": thr, "history": hist,
           "n_params": sum(p.numel() for p in model.parameters()),
           "test": {v: metrics_at(yte[m], p_te[m]) for v, m in views_mask.items()},
           "test_tuned": {v: metrics_at(yte[m], p_te[m], thr) for v, m in views_mask.items()}}
    ckpt.unlink(missing_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab_size": tok.vocab_size, "threshold": thr}, ART / f"{tag}.pt")
    tok.save(ART / f"{tag}_vocab.json")
    return res, p_te


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3); ap.add_argument("--budget", type=float, default=1e9, help="seconds; stop & resume later"); ap.add_argument("--variants", default="cnn_raw,cnn,cnn_noscheme")
    a = ap.parse_args()
    df, X = load(); te = df.split == "test"; y = df["is_malicious"]
    views = {"full": np.ones(te.sum(), bool), "no_raw_ip": (X.loc[te, "has_ip_address"] == 0).to_numpy(),
             "shortcut_breakers": (df.loc[te, "has_path"] != y[te]).to_numpy()}
    results, preds = {}, pd.read_csv(ART / "test_predictions_classical.csv")
    for v in a.variants.split(","):
        name, strip_scheme, strip_www = VARIANTS[v]
        rf, pf = ART / f"{v}_result.json", ART / f"{v}_testpred.npy"
        if rf.exists() and pf.exists():                       # finished in an earlier (time-sliced) run
            results[name], preds[name] = json.load(open(rf)), np.load(pf)
        else:
            res, p = train_one(name, v, strip_scheme, strip_www, a.epochs, a.patience, df, X, views, a.budget)
            if res is None:
                return
            json.dump(res, open(rf, "w"), indent=2, default=float); np.save(pf, p)
            results[name], preds[name] = res, p
        t = results[name]["test"]
        print(f"{name:28s} full F1={t['full']['f1']:.4f} AUC={t['full']['roc_auc']:.4f} | "
              f"breakers F1={t['shortcut_breakers']['f1']:.3f} AUC={t['shortcut_breakers']['roc_auc']:.3f}")
    preds.to_csv(ART / "test_predictions_all.csv", index=False)
    json.dump(results, open(ART / "cnn_results.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
