# Eval Sonuçları — Türkçe RAG embedding karşılaştırması

## Çalışma bilgisi
- tarih: 2026-05-29T20:28:56
- corpus: golden_set/corpus.jsonl
- corpus_chunk: 234
- queries: golden_set/queries.jsonl
- query_sayısı: 22
- modeller: bge-m3-ollama, qwen3-0.6b, baseline-bge-base
- lowercase: True
- topk: 10

## Metrik tablosu
| Model | recall@1 | recall@5 | recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bge-m3-ollama | 0.4242 | 0.6061 | 0.7045 | 0.7835 | 0.6552 |
| qwen3-0.6b | 0.1894 | 0.4015 | 0.4621 | 0.4422 | 0.3687 |
| baseline-bge-base | 0.0909 | 0.2424 | 0.3333 | 0.1966 | 0.2153 |

## Kazanan
**bge-m3-ollama** (NDCG@10 en yüksek).

## Baseline'a göre delta
- **bge-m3-ollama** vs `baseline-bge-base` (NDCG@10): 0.6552 − 0.2153 = ▲ +0.4399
- **qwen3-0.6b** vs `baseline-bge-base` (NDCG@10): 0.3687 − 0.2153 = ▲ +0.1534

> Not: Migrasyon kararı için sadece tek metrik değil, recall@1 (ilk sırada doğru kaynak) ve NDCG@10 (sıralama kalitesi) birlikte değerlendirilmeli. Bkz. 2.0 re-index kuralı (README).
