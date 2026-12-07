"""Helpers for the batch endpoint: de-duplication and CSV rendering."""
from __future__ import annotations

import csv
import io


def dedupe_keep_order(urls: list[str]) -> list[str]:
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u); out.append(u)
    return out


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["url", "verdict", "probability", "cnn_probability", "risk_level"])
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()
