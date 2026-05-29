"""Türkçe RAG için embedding modeli karşılaştırma harness'i.

Alt modüller:
- normalize: Türkçe-doğru metin normalizasyonu (paylaşılan).
- providers: EmbedderProvider arayüzü + model implementasyonları + REGISTRY.
- embed:     corpus'u embed edip cache'ler.
- retrieve:  query embed → cosine → top-k ranked liste.
- score:     recall@k, MRR, NDCG@10 + tablo/özet üretimi.
"""

__version__ = "0.1.0"
