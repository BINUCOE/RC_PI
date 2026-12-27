#!/usr/bin/env bash
# Runs the parts of the replication demo; the first and the third also write to $OUT_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
export OUT_DIR
python docker/evaluate.py
python docker/timing.py
python docker/smoke_main.py
python docker/variants.py
echo "[demo] FINISHED: all parts ran. C1 to C3 are NOT MET with the released classes (see the lines above)."
echo "[demo] The variants are our own tests, made later; they do not change the criteria."
