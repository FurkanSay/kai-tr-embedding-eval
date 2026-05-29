"""Smoke testi — harness'in uçtan uca çalıştığını GERÇEK modellerle doğrular.

Her kayıtlı (gerçek) model için minik fixture üzerinde embed -> retrieve -> score
zinciri koşulur ve metriklerin non-zero olduğu doğrulanır. Amaç doğru skoru
ölçmek değil, pipeline'ın çökmeden anlamlı sonuç ürettiğini garanti etmektir.

NOT: İlk koşuda modeller indirilir (bge-m3 ~2GB, qwen3-0.6b ~1.2GB, bge-base
~0.4GB). CI'da Hugging Face cache'i bu indirmeyi sonraki koşulara taşır.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.embed import embed_corpus, load_corpus
from eval.providers import DEFAULT_MODELS, get_provider
from eval.retrieve import load_queries, retrieve
from eval.score import score_model

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("model_name", DEFAULT_MODELS)
def test_pipeline_non_zero(model_name: str, tmp_path: Path) -> None:
    corpus = load_corpus(FIXTURES / "corpus.jsonl")
    queries = load_queries(FIXTURES / "queries.jsonl")

    provider = get_provider(model_name)
    ids, matrix = embed_corpus(provider, corpus, tmp_path / "cache")

    assert matrix.shape[0] == len(corpus)
    assert matrix.shape[1] == provider.dim

    # topk=5 < 12 doküman: relevant'ın top-5'e girmesi gerçek bir sinyaldir
    # (her şey dönmüyor, yani non-zero metrik anlamlıdır).
    ranked = retrieve(provider, queries, ids, matrix, topk=5)
    scores = score_model(ranked, queries)

    assert scores["MRR"] > 0.0, f"{model_name}: MRR sıfır — retrieval bozuk olabilir"
    assert scores["recall@10"] > 0.0, f"{model_name}: recall sıfır"


def test_mock_provider_offline(tmp_path: Path) -> None:
    """Model indirmeden çalışan hızlı plumbing kontrolü (mock embedder)."""
    corpus = load_corpus(FIXTURES / "corpus.jsonl")
    queries = load_queries(FIXTURES / "queries.jsonl")
    provider = get_provider("mock")
    ids, matrix = embed_corpus(provider, corpus, tmp_path / "cache")
    ranked = retrieve(provider, queries, ids, matrix, topk=5)
    scores = score_model(ranked, queries)
    # mock anlamı yakalamaz; sadece akışın çöktürmeden sonuç ürettiğini doğrula.
    assert set(scores.keys()) >= {"recall@1", "MRR", "NDCG@10"}
