#!/usr/bin/env bash
# Altın küme -> tüm modeller -> metrikler, tek komut.
# Modeller ilk koşuda indirilir (bge-m3, qwen3-0.6b, baseline-bge-base).
set -euo pipefail

# Repo köküne geç (script nereden çağrılırsa çağrılsın).
cd "$(dirname "$0")/.."

# Altın küme yoksa tezden üret (PDF gerekir; Only_tez.pdf gitignore'dadır).
if [ ! -s golden_set/corpus.jsonl ]; then
  echo "corpus.jsonl boş/yok -> tezden üretiliyor..."
  uv run python scripts/build_golden_set.py
fi

uv sync

uv run python -m eval run \
  --corpus golden_set/corpus.jsonl \
  --queries golden_set/queries.jsonl \
  --models bge-m3,qwen3-0.6b,baseline-bge-base \
  --out results

echo
echo "Bitti -> results/summary.md"
