#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ADAPTER="${1:-checkpoints/llama31-alpaca-qlora}"
python -m src.eval --adapter "$ADAPTER" --n 50 --out eval/results.json
