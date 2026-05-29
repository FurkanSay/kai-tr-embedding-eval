"""Anlamsal benzerlik 'gözle kanıt' alıştırması.

İki Türkçe cümle çifti embed edilir ve cosine benzerlikleri kıyaslanır:
  - paraphrase çifti  -> YÜKSEK benzerlik beklenir
  - alakasız çift     -> DÜŞÜK benzerlik beklenir

Bu, embedding'in kelime örtüşmesini değil ANLAMI yakaladığının somut kanıtıdır:
"ertelendi" ve "bir gün sonraya alındı" ortak kelime paylaşmaz ama aynı anlama
gelir; iyi bir model bunları yine de yakın vektörlere yerleştirir.

Kullanım (modeli indirmen gerekir):
    uv run python scripts/sanity_cosine.py                 # bge-m3
    uv run python scripts/sanity_cosine.py --model qwen3-0.6b
"""

from __future__ import annotations

import argparse
import pathlib
import sys

# scripts/ içinden `eval` paketini import edebilmek için repo kökünü yola ekle.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from eval.providers import get_provider  # noqa: E402

# (cümle A, cümle B, etiket)
PAIRS = [
    (
        "Toplantı yarına ertelendi.",
        "Görüşme bir gün sonraya alındı.",
        "paraphrase (yüksek beklenir)",
    ),
    (
        "Toplantı yarına ertelendi.",
        "Kedi bahçede güneşin altında uyuyor.",
        "alakasız (düşük beklenir)",
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Paraphrase vs alakasız cosine demo")
    ap.add_argument("--model", default="bge-m3", help="REGISTRY model adı")
    args = ap.parse_args()

    provider = get_provider(args.model)
    print(f"Model: {provider.name} (dim={provider.dim})\n")

    sims: list[float] = []
    for a, b, label in PAIRS:
        # encode_corpus -> L2-normalize'li, dolayısıyla cosine = nokta çarpımı.
        embs = provider.encode_corpus([a, b])
        cos = float(embs[0] @ embs[1])
        sims.append(cos)
        print(f"[{label}]")
        print(f"  A: {a}")
        print(f"  B: {b}")
        print(f"  cosine = {cos:.4f}\n")

    paraphrase, unrelated = sims[0], sims[1]
    ok = paraphrase > unrelated
    verdict = "EVET ✅" if ok else "HAYIR ❌"
    print(f"Sonuç: paraphrase ({paraphrase:.4f}) > alakasız ({unrelated:.4f}) ? -> {verdict}")
    if not ok:
        print("Beklenmeyen sonuç: model bu çiftte anlamsal ayrımı yakalayamadı.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
