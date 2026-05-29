# kai-tr-embedding-eval

Türkçe RAG için **embedding modeli karşılaştırma** harness'i.

Tek bir soruya deneysel cevap arar: **ana platformda (enterprise-ai-assistant)
hangi embedding modeline geçmeliyiz?** Mevcut prod modeli (fastembed BGE-Base
768d) ile yeni adaylar (bge-m3, Qwen3-Embedding) kendi Türkçe corpus'umuz
üzerinde recall / MRR / NDCG ile kıyaslanır. "Qwen3 global MMTEB lideri" demek
yeterli değil — karar körlemesine değil, **bizim verimizdeki ölçümle** verilir.

> Bu repo bilinçli olarak ana repo'dan ayrıdır. Ana repo'da kararın gerekçesi
> olarak sadece buraya bir link bırakılır; eval gürültüsü PR akışına girmez.

---

## Neden ayrı bir eval? — 2.0 re-index kuralı

Embedding modeli değiştirmek ucuz bir konfig değişikliği değildir:

> **2.0 re-index kuralı:** Embedding modeli değişti → eski vektörler **hiçbir
> işe yaramaz**. Boyut (768 vs 1024) ya da vektör dağılımı farklıdır; eski ve
> yeni vektörler **aynı uzayda karşılaştırılamaz / karıştırılamaz**. Geçiş =
> **tüm corpus'u sıfırdan yeniden embed etmek** (re-index).

Maliyeti yüksek ve geri dönüşü zahmetli olduğu için, geçişten **önce** kendi
verimizde ölçüp emin olmak gerekir. Bu repo o ölçümü yapar.

---

## Karşılaştırılan modeller (ilk tur)

| Anahtar | Model | Boyut | Not |
| --- | --- | --- | --- |
| `bge-m3` | `BAAI/bge-m3` | 1024 | Çok dilli, dense (sentence-transformers) |
| `qwen3-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | 1024 | 2026 MMTEB lideri; query'de instruction prompt'u |
| `baseline-bge-base` | `BAAI/bge-base-en-v1.5` | 768 | **Mevcut prod baseline** (fastembed). İngilizce-odaklı; Türkçede düşük çıkması beklenir |

Yeni model eklemek = [`eval/providers.py`](eval/providers.py) içindeki
`REGISTRY`'ye tek satır.

> Baseline model id'si prod ile birebir aynı olmalı. enterprise-ai-assistant
> tarafındaki fastembed model adını teyit edip gerekirse `REGISTRY`'yi güncelle.

---

## Altın küme (golden set)

Altın küme, sahibinin yüksek lisans tezinden üretilmiştir — **bildiğimiz bir
konu** olduğu için doğru cevap (relevant) etiketlemesi güvenilirdir.

- **corpus** ([golden_set/corpus.jsonl](golden_set/corpus.jsonl)): tez PDF'i
  [`scripts/build_golden_set.py`](scripts/build_golden_set.py) ile temizlenip
  ~700 karakterlik pasajlara bölünür (`{id, text, source}`). Üst bilgi/sayfa
  numaraları atılır; kapak, içindekiler, dizinler ve kaynakça hariç tutulur.
- **queries** ([golden_set/queries.jsonl](golden_set/queries.jsonl)): Türkçe
  factual sorular (`{q_id, query, relevant_ids[]}`). `relevant_ids`, cevabı
  doğrudan içeren chunk(lar)dır ve tek tek corpus'ta okunarak doğrulanmıştır.
- **Etiketleme politikası:** Bir chunk, soruyu **kendi başına** karşılayacak
  kadar açık cevap içeriyorsa relevant sayılır (özet/sonuç + ilgili bölüm
  gövdesi). Türkçe sorularda Türkçe kaynak chunk'lar hedeflenir.

> **Gizlilik:** Tez savunma öncesi olduğundan bu repo **private** tutulur. Ham
> PDF (`Only_tez.pdf`) commit edilmez (`.gitignore`); yalnızca chunk'lanmış
> metin corpus'ta yer alır. corpus'u yeniden üretmek için ham PDF'i repo köküne
> koyup `build_golden_set.py` çalıştır.

---

## Türkçe normalizasyon

corpus ve query **aynı** normalizasyondan geçer (tutarlılık şart). Varsayılan:
NFC + whitespace sadeleştirme + **Türkçe-doğru lowercase**.

> Türkçe lowercase tuzağı: `"I".lower()` → `"i"` (İngilizce). Doğrusu
> `I → ı` ve `İ → i`. [`eval/normalize.py`](eval/normalize.py) bunu `.lower()`
> öncesi elle çevirir. Örn. "IMU" → "ımu"; corpus ve query aynı şekilde
> dönüştüğü için eşleşme bozulmaz. `--no-lowercase` ile cased ham metni de
> deneyebilirsin.

---

## Metrikler (kısa kavram)

- **recall@k** — doğru kaynak, ilk *k* sonuç içinde mi? (kaynak bulma oranı)
- **MRR** — ilk doğru kaynağın sırası ne kadar üstte? (`1/rank` ortalaması)
- **NDCG@10** — sıralama kalitesi; doğru kaynaklar ne kadar üstteyse o kadar yüksek.

RAG için **recall@1** (ilk sıraya doğru kaynağı koymak) ve **NDCG@10**
(sıralama) birlikte bakılması gereken iki ana sinyaldir.

---

## Kurulum & çalıştırma

[uv](https://docs.astral.sh/uv/) ile, Python 3.12:

```bash
uv sync

# Tüm modeller + tüm metrikler, tek komut (modeller ilk koşuda iner):
bash scripts/run-all.sh
# veya doğrudan:
uv run python -m eval run \
  --corpus golden_set/corpus.jsonl \
  --queries golden_set/queries.jsonl \
  --models bge-m3,qwen3-0.6b,baseline-bge-base
```

Sonuç [results/summary.md](results/summary.md) (insan-okur tablo + kazanan +
baseline'a göre delta) ve `results/raw.json` olarak yazılır.

### "Anlamı gözle gör" alıştırması

Embedding'in kelime değil **anlam** yakaladığını somut görmek için:

```bash
uv run python scripts/sanity_cosine.py            # bge-m3
```

Paraphrase çifti ("Toplantı yarına ertelendi" / "Görüşme bir gün sonraya
alındı") yüksek; alakasız çift düşük cosine vermeli. Ortak kelime olmadan yüksek
benzerlik = modelin anlamı kavradığının kanıtı.

---

## Sonuçlar

**TBD — eval henüz koşmadı.** Modeller indirilip `run-all.sh` çalıştırılınca
[results/summary.md](results/summary.md) güncellenecek.

| Model | recall@1 | recall@5 | recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bge-m3 | TBD | TBD | TBD | TBD | TBD |
| qwen3-0.6b | TBD | TBD | TBD | TBD | TBD |
| baseline-bge-base | TBD | TBD | TBD | TBD | TBD |

---

## Yapı

```
eval/        harness: normalize, providers (REGISTRY), embed, retrieve, score, __main__
golden_set/  corpus.jsonl + queries.jsonl (tezden üretilmiş)
scripts/     build_golden_set.py, run-all.sh, sanity_cosine.py
tests/       fixtures/ + test_smoke.py (CI: gerçek modellerle uçtan uca)
results/     summary.md (insan-okur), raw.json (gitignore)
```

CI ([.github/workflows/smoke.yml](.github/workflows/smoke.yml)): minik fixture
üzerinde üç modeli de koşturup metriklerin non-zero olduğunu doğrular.

## Lisans

MIT — bkz. [LICENSE](LICENSE).
