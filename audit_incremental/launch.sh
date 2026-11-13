#!/usr/bin/env bash
set -euo pipefail
source /home/vivian/miniconda3/etc/profile.d/conda.sh
conda activate loki
cd /home/vivian/Desktop/runyangl/loki
export PYTHONUNBUFFERED=1
exec python -m audit_incremental.pipeline --target 500000 --initial-checkpoint 500000 --workers 32
