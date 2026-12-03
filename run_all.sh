#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=scripts
python scripts/make_cine.py --groups MINF,NOR           2>&1 | tee logs/cine.log
python scripts/vlm_reason.py --groups MINF,NOR --limit 2 2>&1 | tee logs/vlm_smoke.log   # smoke test
python scripts/vlm_reason.py --groups MINF,NOR --reason  2>&1 | tee logs/vlm.log         # resumes, skips done
python scripts/evaluate.py                               2>&1 | tee logs/eval.log
python scripts/figure.py patient001 patient061
