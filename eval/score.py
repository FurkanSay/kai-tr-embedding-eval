"""Retrieval metrikleri + tablo/özet üretimi.

Metrikler (binary relevance, query başına hesaplanıp ortalanır):
- recall@k : top-k içindeki ilgili doküman sayısı / toplam ilgili doküman.
- MRR      : ilk ilgili dokümanın 1/rank değeri.
- NDCG@10  : sıralama kalitesini logaritmik indirimle ölçer (DCG / ideal DCG).

Saf Python/numpy ile yazıldı (şeffaflık + sıfır ağır bağımlılık).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

METRIC_ORDER = ["recall@1", "recall@5", "recall@10", "MRR", "NDCG@10"]


def recall_at_k(ranked_ids: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    hits = sum(1 for r in ranked_ids[:k] if r in rel)
    return hits / len(rel)


def mrr(ranked_ids: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    for i, r in enumerate(ranked_ids, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: Sequence[str], k: int = 10) -> float:
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked_ids[:k], start=1) if r in rel)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def score_model(ranked_lists: list[list[str]], queries: list[dict]) -> dict[str, float]:
    """Bir modelin query'ler üzerindeki ortalama metriklerini döner."""
    n = len(queries)
    if n == 0:
        return {m: 0.0 for m in METRIC_ORDER}
    acc = dict.fromkeys(METRIC_ORDER, 0.0)
    for ranked, q in zip(ranked_lists, queries, strict=True):
        rel = q["relevant_ids"]
        acc["recall@1"] += recall_at_k(ranked, rel, 1)
        acc["recall@5"] += recall_at_k(ranked, rel, 5)
        acc["recall@10"] += recall_at_k(ranked, rel, 10)
        acc["MRR"] += mrr(ranked, rel)
        acc["NDCG@10"] += ndcg_at_k(ranked, rel, 10)
    return {m: acc[m] / n for m in METRIC_ORDER}


def to_markdown_table(scores_by_model: dict[str, dict[str, float]]) -> str:
    header = "| Model | " + " | ".join(METRIC_ORDER) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in METRIC_ORDER) + " |"
    lines = [header, sep]
    for model, sc in scores_by_model.items():
        cells = " | ".join(f"{sc[m]:.4f}" for m in METRIC_ORDER)
        lines.append(f"| {model} | {cells} |")
    return "\n".join(lines)


def _winner_and_deltas(
    scores_by_model: dict[str, dict[str, float]],
    baseline: str | None,
    key_metric: str = "NDCG@10",
) -> tuple[str, list[str]]:
    winner = max(scores_by_model, key=lambda m: scores_by_model[m][key_metric])
    lines: list[str] = []
    if baseline and baseline in scores_by_model:
        base = scores_by_model[baseline]
        for model, sc in scores_by_model.items():
            if model == baseline:
                continue
            d = sc[key_metric] - base[key_metric]
            arrow = "▲" if d > 0 else ("▼" if d < 0 else "=")
            lines.append(
                f"- **{model}** vs `{baseline}` ({key_metric}): "
                f"{sc[key_metric]:.4f} − {base[key_metric]:.4f} = {arrow} {d:+.4f}"
            )
    return winner, lines


def write_summary(
    scores_by_model: dict[str, dict[str, float]],
    out_dir: str | Path,
    meta: dict,
    baseline: str | None = None,
) -> Path:
    """`summary.md` (insan-okur) + `raw.json` (ham) yazar. summary.md yolunu döner."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = to_markdown_table(scores_by_model)
    winner, deltas = _winner_and_deltas(scores_by_model, baseline)

    meta_lines = "\n".join(f"- {k}: {v}" for k, v in meta.items())
    body = f"""# Eval Sonuçları — Türkçe RAG embedding karşılaştırması

## Çalışma bilgisi
{meta_lines}

## Metrik tablosu
{table}

## Kazanan
**{winner}** (NDCG@10 en yüksek).

## Baseline'a göre delta
"""
    body += ("\n".join(deltas) + "\n") if deltas else "_(baseline tabloda değil)_\n"
    body += (
        "\n> Not: Migrasyon kararı için sadece tek metrik değil, recall@1 "
        "(ilk sırada doğru kaynak) ve NDCG@10 (sıralama kalitesi) birlikte "
        "değerlendirilmeli. Bkz. 2.0 re-index kuralı (README).\n"
    )

    summary_path = out / "summary.md"
    summary_path.write_text(body, encoding="utf-8")

    raw = {"meta": meta, "scores": scores_by_model, "winner": winner, "baseline": baseline}
    (out / "raw.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_path
