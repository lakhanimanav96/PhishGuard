"""Lexical URL feature extraction.

The 17 training CSV columns were produced by an undocumented script. The
definitions below were reverse-engineered column by column and are verified
against every row of the CSV in ``tests/test_features.py`` (>= 99.9% match per
feature). Using the *same* definitions at inference time is what guarantees
that the live app sees the same feature distribution as training.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "url_length", "has_ip_address", "dot_count", "https_flag", "url_entropy",
    "token_count", "subdomain_count", "query_param_count", "tld_length",
    "path_length", "has_hyphen_in_domain", "number_of_digits", "tld_popularity",
    "suspicious_file_extension", "domain_name_length", "percentage_numeric_chars",
]

_IPV4 = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")   # anywhere in the URL
_TOKEN_SPLIT = re.compile(r"[./?=&]")                       # empty tokens are counted
POPULAR_TLDS = frozenset({"com", "org", "net", "edu", "gov"})
SUSPICIOUS_SUFFIXES = ("exe", "zip", "bin", "apk", "cmd", "js")  # suffix of the path


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _host(url: str) -> str:
    try:
        return urlparse(url).netloc
    except ValueError:  # malformed IPv6 etc.
        return ""


def extract_features(url: str) -> dict:
    """Return the 16 numeric features for one raw URL string."""
    url = str(url).strip()
    try:
        p = urlparse(url)
        host, path, query = p.netloc, p.path, p.query
    except ValueError:
        host, path, query = "", "", ""
    parts = host.split(".")
    n_digits = sum(ch.isdigit() for ch in url)
    return {
        "url_length": len(url),
        "has_ip_address": int(bool(_IPV4.search(url))),
        "dot_count": url.count("."),
        "https_flag": int(url.startswith("https")),
        "url_entropy": shannon_entropy(url),
        "token_count": len(_TOKEN_SPLIT.split(url)),
        # NOTE: intentionally *not* clipped at 0 (-1 for scheme-less URLs) to match training data
        "subdomain_count": len(parts) - 2,
        "query_param_count": len(query.split("&")),
        "tld_length": len(parts[-1]),   # includes ':port' for IP hosts, as in training data
        "path_length": len(path),
        "has_hyphen_in_domain": int("-" in host),
        "number_of_digits": n_digits,
        "tld_popularity": int(parts[-1].lower() in POPULAR_TLDS),
        "suspicious_file_extension": int(path.lower().endswith(SUSPICIOUS_SUFFIXES)),
        "domain_name_length": len(parts[-2]) if len(parts) > 1 else len(parts[0]),
        "percentage_numeric_chars": 100.0 * n_digits / len(url) if url else 0.0,
    }


def extract_features_df(urls) -> pd.DataFrame:
    """Vectorised-ish helper: list/Series of URLs -> DataFrame (FEATURE_NAMES order)."""
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES)
