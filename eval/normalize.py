"""Türkçe-doğru metin normalizasyonu.

Neden ayrı bir modül: corpus ve query AYNI normalizasyondan geçmeli; aksi
halde dağılım kayar ve cosine eşleşmesi bozulur. Tek bir doğru fonksiyon
hem embed hem retrieve tarafında kullanılır.

Türkçe lowercase tuzağı: Python `"I".lower()` -> "i" verir (İngilizce kuralı).
Türkçe'de doğrusu:
    I  (U+0049)  -> ı (U+0131, noktasız i)
    İ  (U+0130)  -> i (U+0069)
Bu yüzden `.lower()` çağrılmadan ÖNCE bu iki harf elle çevrilir; geri kalan
büyük harfler (Ç/Ş/Ğ/Ö/Ü ...) standart `.lower()` tarafından doğru indirilir.
"""

from __future__ import annotations

import unicodedata

# `.lower()` öncesi uygulanan büyük-i ayrımı. Sıra önemli değil; iki ayrı
# kod noktası eşlenir.
_TR_UPPER_I = str.maketrans({"İ": "i", "I": "ı"})


def turkish_lower(text: str) -> str:
    """Türkçe locale'e uygun küçük harfe çevirir (dotted-i kırılmadan)."""
    return text.translate(_TR_UPPER_I).lower()


def normalize(text: str, lowercase: bool = True) -> str:
    """Embed/retrieve öncesi paylaşılan normalizasyon.

    Adımlar:
      1. Unicode NFC (ayrık birleşik karakterleri tek forma getirir; örn.
         "i" + birleşik nokta -> tek kod noktası).
      2. Whitespace sadeleştirme (PDF'den gelen çoklu boşluk/satır sonu).
      3. (opsiyonel) Türkçe-doğru lowercase.

    `lowercase=False` ile cased modelleri (bge-m3, Qwen3) ham metinle de
    kıyaslayabilirsin; varsayılan True (prod RAG pipeline'ı ile parite).
    """
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    if lowercase:
        text = turkish_lower(text)
    return text
