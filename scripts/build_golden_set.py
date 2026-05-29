"""Tez PDF'inden altın küme corpus'u üretir (deterministik, tekrar üretilebilir).

Kullanım:
    python scripts/build_golden_set.py --pdf Only_tez.pdf --out golden_set/corpus.jsonl

Adımlar:
  1. pypdf ile sayfa metinleri çıkarılır.
  2. Tekrarlayan üstbilgi satırı ve yalın sayfa numaraları atılır; NFC normalize.
  3. Kapsam: ÖZET + ABSTRACT + gövde (GİRİŞ -> SONUÇLAR). Kapak/onay/teşekkür/
     içindekiler/tablo-şekil dizini/simgeler/KAYNAKLAR/özgeçmiş atlanır.
  4. Her sayfa, ~700 karakterlik pasajlara bölünür; her chunk {id, text, source}.

NOT: corpus'a metin CASED (okunur) yazılır. Türkçe lowercase normalizasyonu
embed anında (eval.normalize) uygulanır — burada değil.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

# 1-indexed PDF sayfaları (bu teze özgü): ÖZET ve ABSTRACT.
ABSTRACT_PAGES = (3, 4)
# Gövde GİRİŞ'in başladığı PDF sayfası.
BODY_START = 12
# KAYNAKLAR bulunamazsa kullanılacak güvenli üst sınır.
BODY_END_FALLBACK = 95

# Tekrarlayan üstbilgi (her gövde sayfasının başında).
_HEADER_RE = re.compile(r"Furkan Say,\s*Yüksek Lisans Tezi.*?Mersin Üniversitesi,?\s*20\d\d")
# Yalın sayfa numarası satırı.
_PAGENUM_RE = re.compile(r"^\s*\d{1,3}\s*$")
# Cümle sınırı: nokta/ünlem/soru + boşluk + büyük harfle başlayan sonraki cümle.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9])")


def clean_page(text: str) -> str:
    text = _HEADER_RE.sub(" ", text)
    lines = [ln for ln in text.splitlines() if not _PAGENUM_RE.match(ln)]
    text = " ".join(lines)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_body_end(reader: PdfReader) -> int:
    """KAYNAKLAR başlığının olduğu PDF sayfasını bulur (gövde buraya kadar)."""
    for i in range(BODY_START, len(reader.pages) + 1):
        text = clean_page(reader.pages[i - 1].extract_text() or "")
        if re.match(r"\s*KAYNAKLAR\b", text[:60]):
            return i
    return min(BODY_END_FALLBACK, len(reader.pages) + 1)


def pack_sentences(sentences: list[str], target: int, hard_max: int) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        cand = f"{buf} {s}".strip() if buf else s
        if len(cand) <= hard_max:
            buf = cand
        else:
            if buf:
                chunks.append(buf)
            buf = s
        if len(buf) >= target:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def page_chunks(text: str, target: int, hard_max: int, min_chars: int) -> list[str]:
    sentences = _SENT_SPLIT.split(text)
    return [c for c in pack_sentences(sentences, target, hard_max) if len(c) >= min_chars]


def build(pdf_path: Path, out_path: Path, target: int, hard_max: int, min_chars: int) -> int:
    reader = PdfReader(str(pdf_path))
    body_end = find_body_end(reader)

    included = list(ABSTRACT_PAGES) + list(range(BODY_START, body_end))
    rows: list[dict] = []
    cid = 1
    for page in included:
        if page > len(reader.pages):
            break
        text = clean_page(reader.pages[page - 1].extract_text() or "")
        for chunk in page_chunks(text, target, hard_max, min_chars):
            rows.append({"id": f"c{cid:04d}", "text": chunk, "source": f"Only_tez.pdf:p{page}"})
            cid += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"corpus yazıldı: {out_path}  ({len(rows)} chunk, "
        f"gövde sayfaları {BODY_START}-{body_end - 1})"
    )
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Tez PDF -> golden_set/corpus.jsonl")
    p.add_argument("--pdf", default="Only_tez.pdf")
    p.add_argument("--out", default="golden_set/corpus.jsonl")
    p.add_argument("--target", type=int, default=700, help="hedef chunk uzunluğu (karakter)")
    p.add_argument("--hard-max", type=int, default=1200, help="bir chunk'ın üst sınırı")
    p.add_argument("--min-chars", type=int, default=120, help="bundan kısa chunk'lar atılır")
    args = p.parse_args()
    build(Path(args.pdf), Path(args.out), args.target, args.hard_max, args.min_chars)


if __name__ == "__main__":
    main()
