"""Pipeline B: character-level 1D CNN for URL classification."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PAD, UNK = 0, 1
_WWW = re.compile(r"^((?:[a-zA-Z][a-zA-Z0-9+.\-]*://)?)www\.", re.I)


class CharTokenizer:
    """Maps URL characters to integer ids. Fit on TRAIN URLs only."""

    def __init__(self, max_len: int = 200, min_count: int = 5, strip_scheme: bool = False, strip_www: bool = False):
        self.max_len, self.min_count, self.strip_scheme, self.strip_www = max_len, min_count, strip_scheme, strip_www
        self.char2id: dict[str, int] = {}

    def _prep(self, url: str) -> str:
        url = str(url).strip()
        if self.strip_www:   # 99% of legitimate training URLs start with 'www.' -> shortcut; remove it
            url = _WWW.sub(r"\1", url)
        if self.strip_scheme and "://" in url:
            url = url.split("://", 1)[1]
        return url

    def fit(self, urls) -> "CharTokenizer":
        counts = Counter(ch for u in urls for ch in self._prep(u))
        chars = sorted(c for c, n in counts.items() if n >= self.min_count)
        self.char2id = {c: i + 2 for i, c in enumerate(chars)}   # 0 = PAD, 1 = UNK
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.char2id) + 2

    def encode(self, urls) -> np.ndarray:
        out = np.zeros((len(urls), self.max_len), dtype=np.int64)
        for i, u in enumerate(urls):
            ids = [self.char2id.get(ch, UNK) for ch in self._prep(u)[: self.max_len]]
            out[i, : len(ids)] = ids
        return out

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"max_len": self.max_len, "min_count": self.min_count,
                                          "strip_scheme": self.strip_scheme, "strip_www": self.strip_www, "char2id": self.char2id}))

    @classmethod
    def load(cls, path) -> "CharTokenizer":
        d = json.loads(Path(path).read_text())
        t = cls(d["max_len"], d["min_count"], d["strip_scheme"], d.get("strip_www", False)); t.char2id = d["char2id"]
        return t


class URLCharCNN(nn.Module):
    """Embedding -> parallel Conv1d (k=3,5,7) -> global max+avg pool -> Dropout -> MLP -> logit."""

    def __init__(self, vocab_size: int, emb_dim: int = 32, n_filters: int = 64,
                 kernel_sizes=(3, 5, 7), dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, n_filters, k, padding=k // 2) for k in kernel_sizes])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * n_filters * len(kernel_sizes), 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # x: (B, L) int64
        mask = (x != PAD).unsqueeze(1)                             # (B, 1, L)
        h = self.emb(x).transpose(1, 2)                            # (B, E, L)
        feats = []
        for conv in self.convs:
            a = torch.relu(conv(h))                                # (B, F, L)
            feats.append(a.masked_fill(~mask, -1e9).max(dim=2).values)             # max-pool ignoring PAD
            feats.append((a * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1))     # avg-pool ignoring PAD
        return self.head(self.drop(torch.cat(feats, dim=1))).squeeze(1)

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Length-sorted batches, each trimmed to its longest URL (same result, much faster)."""
        self.eval()
        lens = (x != PAD).sum(1); order = np.argsort(lens); out = np.zeros(len(x), dtype=np.float32)
        for i in range(0, len(x), batch_size):
            idx = order[i:i + batch_size]
            xb = x[idx][:, : max(int(lens[idx].max()), 1)]
            out[idx] = torch.sigmoid(self(torch.from_numpy(xb))).numpy()
        return out
