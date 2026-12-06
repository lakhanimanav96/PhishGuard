"""Clean the raw LegitPhish CSV and write ``data/processed/clean.csv``.

* drops rows with a missing label and duplicate URLs
* converts the label so that the POSITIVE class is malicious (see notebook 01)
* adds ``group`` (registered domain / IP) used for leakage-free splitting
* adds ``has_path`` (used for the shortcut-breaker stress test)
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

RAW = Path("data/raw/url_features_extracted1.csv")
OUT = Path("data/processed/clean.csv")
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_SECOND_LEVEL = {"co", "com", "org", "net", "edu", "gov", "ac", "or", "ne", "go"}


def registered_domain(url: str) -> str:
    """Cheap eTLD+1 approximation (no network / PSL needed). IPs map to the IP itself."""
    u = str(url).strip()
    if "://" not in u:
        u = "http://" + u
    try:
        host = urlparse(u).netloc.lower().split("@")[-1].split(":")[0]
    except ValueError:
        return u[:50]
    if _IPV4.match(host):
        return host
    labels = [l for l in host.split(".") if l]
    if len(labels) <= 2:
        return ".".join(labels) or u[:50]
    if len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL:   # e.g. foo.co.uk, x.edu.pe
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def has_path(url: str) -> int:
    u = re.sub(r"^\w+:/*", "", str(url))
    return int(bool(re.search(r"/.+", u)))


def clean(raw: Path = RAW, out: Path = OUT) -> pd.DataFrame:
    df = pd.read_csv(raw, usecols=["URL", "ClassLabel"])
    n0 = len(df)
    df = df.dropna(subset=["ClassLabel"]).drop_duplicates("URL").reset_index(drop=True)
    df["url"] = df["URL"].astype(str).str.strip()
    df["is_malicious"] = (1 - df["ClassLabel"]).astype(int)   # 0 = legit, 1 = malicious
    df["group"] = df["url"].map(registered_domain)
    df["has_path"] = df["url"].map(has_path)
    df = df[["url", "is_malicious", "group", "has_path"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"cleaned {n0} -> {len(df)} rows | malicious share {df.is_malicious.mean():.1%} | "
          f"{df.group.nunique()} unique groups -> {out}")
    return df


if __name__ == "__main__":
    clean()
