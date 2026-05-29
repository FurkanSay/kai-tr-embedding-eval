"""Eval harness CLI.

Örnek:
    uv run python -m eval run \\
        --corpus golden_set/corpus.jsonl \\
        --queries golden_set/queries.jsonl \\
        --models bge-m3,qwen3-0.6b,baseline-bge-base

Akış: corpus yükle -> her model için embed (cache) -> query retrieve -> skorla
-> results/summary.md + results/raw.json yaz + tabloyu bas.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys

from .embed import embed_corpus, load_corpus
from .providers import BASELINE_MODEL, DEFAULT_MODELS, get_provider
from .retrieve import load_queries, retrieve
from .score import score_model, to_markdown_table, write_summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eval", description="Türkçe RAG embedding eval harness")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="embed -> retrieve -> score uçtan uca")
    run.add_argument("--corpus", default="golden_set/corpus.jsonl")
    run.add_argument("--queries", default="golden_set/queries.jsonl")
    run.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="virgülle ayrık model adları (REGISTRY anahtarları)",
    )
    run.add_argument("--out", default="results", help="sonuç dizini")
    run.add_argument("--cache", default="cache", help="embed cache dizini")
    run.add_argument("--topk", type=int, default=10)
    run.add_argument(
        "--no-lowercase",
        action="store_true",
        help="Türkçe lowercase'i kapat (cased modelleri ham metinle dene)",
    )
    run.add_argument("--force", action="store_true", help="cache'i yok say, yeniden embed et")
    return p


def _run(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus)
    queries = load_queries(args.queries)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    lowercase = not args.no_lowercase

    if not corpus:
        print(f"UYARI: corpus boş ({args.corpus}). Altın kümeyi doldur.", file=sys.stderr)
    if not queries:
        print(f"UYARI: queries boş ({args.queries}). Soruları ekle.", file=sys.stderr)

    print(
        f"corpus={len(corpus)} chunk | queries={len(queries)} | "
        f"models={models} | lowercase={lowercase} | topk={args.topk}\n"
    )

    scores: dict[str, dict[str, float]] = {}
    for name in models:
        print(f"[{name}] yükleniyor + embed ediliyor ...")
        provider = get_provider(name)
        ids, matrix = embed_corpus(provider, corpus, args.cache, lowercase, args.force)
        ranked = retrieve(provider, queries, ids, matrix, args.topk, lowercase)
        scores[name] = score_model(ranked, queries)
        print(f"[{name}] dim={provider.dim} -> {scores[name]}")

    print("\n" + to_markdown_table(scores))

    meta = {
        "tarih": _dt.datetime.now().isoformat(timespec="seconds"),
        "corpus": args.corpus,
        "corpus_chunk": len(corpus),
        "queries": args.queries,
        "query_sayısı": len(queries),
        "modeller": ", ".join(models),
        "lowercase": lowercase,
        "topk": args.topk,
    }
    baseline = BASELINE_MODEL if BASELINE_MODEL in scores else None
    summary = write_summary(scores, args.out, meta, baseline=baseline)
    print(f"\nÖzet yazıldı: {summary}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return _run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
