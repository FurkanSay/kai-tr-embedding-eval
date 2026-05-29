"""Corpus embed + cache.

Her model için corpus vektörleri `cache/{model_name}/corpus.npy` olarak
saklanır; yan dosya `ids.json` chunk id sırasını tutar. Aynı corpus tekrar
koşulduğunda yeniden embed edilmez (model indirme/inference pahalıdır).
Corpus id listesi değişirse cache geçersiz sayılır.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .normalize import normalize
from .providers import EmbedderProvider


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus(path: str | Path) -> list[dict]:
    """corpus.jsonl -> [{id, text, source}, ...]."""
    rows = read_jsonl(path)
    for r in rows:
        if "id" not in r or "text" not in r:
            raise ValueError(f"corpus satırında 'id' ve 'text' zorunlu: {r}")
    return rows


def embed_corpus(
    provider: EmbedderProvider,
    corpus: list[dict],
    cache_dir: str | Path,
    lowercase: bool = True,
    force: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Corpus'u embed eder (cache varsa kullanır). (ids, matrix) döner."""
    # Cache anahtarı normalize ayarını içermeli: lowercase açık/kapalı farklı
    # vektörler üretir; aksi halde --no-lowercase yanlışlıkla eski cache'i okur.
    cdir = Path(cache_dir) / provider.name / f"lc{int(lowercase)}"
    npy = cdir / "corpus.npy"
    idsf = cdir / "ids.json"
    ids = [str(r["id"]) for r in corpus]

    if npy.exists() and idsf.exists() and not force:
        cached_ids = json.loads(idsf.read_text(encoding="utf-8"))
        if cached_ids == ids:
            return ids, np.load(npy)

    texts = [normalize(r["text"], lowercase=lowercase) for r in corpus]
    matrix = provider.encode_corpus(texts)

    cdir.mkdir(parents=True, exist_ok=True)
    np.save(npy, matrix)
    idsf.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    return ids, matrix
