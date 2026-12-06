"""Domain-grouped, stratified 70/15/15 split (no registered domain appears in 2 splits)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

IN = Path("data/processed/clean.csv")
OUT = Path("data/processed/split.csv")


def make_split(df: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Return a Series of 'train'/'val'/'test' aligned with df.

    7 stratified group folds -> 1 test (~14%); remaining 6 folds -> 1 val (~14%); rest train (~71%).
    """
    y, g = df["is_malicious"], df["group"]
    split = pd.Series("train", index=df.index)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(df, y, g))
    split.iloc[test_idx] = "test"
    rest = df.iloc[rest_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    _, val_rel = next(sgkf2.split(rest, rest["is_malicious"], rest["group"]))
    split.iloc[rest.index[val_rel]] = "val"
    return split


def main():
    df = pd.read_csv(IN)
    df["split"] = make_split(df)
    # --- sanity: zero leakage ---
    gs = {s: set(df.loc[df.split == s, "group"]) for s in ("train", "val", "test")}
    assert not (gs["train"] & gs["val"] or gs["train"] & gs["test"] or gs["val"] & gs["test"]), "group leakage!"
    print(df.groupby("split").is_malicious.agg(rows="size", malicious_share="mean").round(3))
    df.to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
