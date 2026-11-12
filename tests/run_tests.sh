#!/bin/bash
# CPU smoke tests: CLE vs brute force, then overfit 50 French sentences with a tiny random encoder.
set -euo pipefail
cd "$(dirname "$0")/.."
python tests/test_mst.py
TB=${1:?usage: tests/run_tests.sh UD_French-GSD-dir}
python tests/make_tiny_encoder.py /tmp/udmono_tiny $TB/*-ud-train.conllu
python -m udmono.train --encoder /tmp/udmono_tiny --train $TB/*-ud-train.conllu --dev x --out /tmp/udmono_overfit \
  --overfit 50 --lora-r 0 --lr-enc 1e-3 --max-steps 300 --eval-every 150 --batch-size 16
