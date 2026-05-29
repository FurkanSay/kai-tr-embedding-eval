# Ablasyon: Türkçe lowercase etkisi

Caveat kontrolü: "Türkçe lowercase, cased/instruction tabanlı Qwen3'ü haksız
yere düşürüyor olabilir mi?" — `--no-lowercase` ile aynı corpus/query üzerinde
tekrar koşuldu (2026-05-29, 234 chunk, 22 soru, topk=10).

## no-lowercase (lowercase=False)

| Model | recall@1 | recall@5 | recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bge-m3-ollama | 0.4621 | 0.6136 | 0.7424 | 0.8373 | 0.6864 |
| qwen3-0.6b | 0.1970 | 0.4318 | 0.5606 | 0.4693 | 0.4243 |
| baseline-bge-base | 0.0909 | 0.2424 | 0.3333 | 0.1989 | 0.2162 |

## Lowercase açık vs kapalı (NDCG@10)

| Model | lowercase=True | lowercase=False | Δ |
| --- | ---: | ---: | ---: |
| bge-m3-ollama | 0.6552 | 0.6864 | +0.0312 |
| qwen3-0.6b | 0.3687 | 0.4243 | +0.0556 |
| baseline-bge-base | 0.2153 | 0.2162 | +0.0009 |

## Çıkarımlar

1. **Lowercase tüm cased modellere hafif zarar veriyor**, en çok Qwen3'e
   (+0.056). Caveat doğru: cased/instruction modeller minimal normalize'ı
   tercih eder. (İngilizce baseline'da fark ~0 — Türkçe lowercase onu zaten
   etkilemiyor.)
2. **Sonuç değişmiyor:** Qwen3 no-lowercase'de bile (0.4243) bge-m3'ün çok
   altında (0.6864). Yani lowercase confound'u kararı çevirmiyor —
   **bge-m3 her iki ayarda da net kazanan.**
3. **Aksiyon:** prod pipeline'da Türkçe için **lowercase'i kapatmayı**
   değerlendir; küçük ama tutarlı bir kazanç. (Bu repo'nun varsayılanı prod ile
   parite için lowercase=True; canonical tablo [summary.md](summary.md).)

Yeniden üretmek: `uv run python -m eval run --no-lowercase --models bge-m3-ollama,qwen3-0.6b,baseline-bge-base`
