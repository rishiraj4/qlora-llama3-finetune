#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.train --config configs/alpaca.yaml "$@"
