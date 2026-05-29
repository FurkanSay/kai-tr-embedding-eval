"""Query embed -> cosine -> sıralı doküman listesi.

Corpus ve query vektörleri L2-normalize'li olduğu için cosine benzerliği
basit nokta çarpımıdır. Her query için en yüksek benzerlikli `topk` doküman
id'si (sıralı) döner; skorlama bu sıralı listeler üzerinden yapılır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .embed import read_jsonl
from .normalize import normalize
from .providers import EmbedderProvider


def load_queries(path: str | Path) -> list[dict]:
    """queries.jsonl -> [{q_id, query, relevant_ids: [...]}, ...]."""
    rows = read_jsonl(path)
    for r in rows:
        if "query" not in r or "relevant_ids" not in r:
            raise ValueError(f"query satırında 'query' ve 'relevant_ids' zorunlu: {r}")
        r["relevant_ids"] = [str(x) for x in r["relevant_ids"]]
    return rows


def retrieve(
    provider: EmbedderProvider,
    queries: list[dict],
    corpus_ids: list[str],
    corpus_matrix: np.ndarray,
    topk: int = 10,
    lowercase: bool = True,
) -> list[list[str]]:
    """Her query için sıralı (en benzerden aza) doküman id listesi döner."""
    qtexts = [normalize(q["query"], lowercase=lowercase) for q in queries]
    qmat = provider.encode_queries(qtexts)  # [Q, dim], normalize'li
    sims = qmat @ corpus_matrix.T  # [Q, N] cosine

    k = min(topk, len(corpus_ids))
    ranked: list[list[str]] = []
    for row in sims:
        # En yüksek k skoru azalan sırada al.
        top_idx = np.argsort(-row)[:k]
        ranked.append([corpus_ids[i] for i in top_idx])
    return ranked
