#!/usr/bin/env bash
set -euo pipefail
source /home/vivian/miniconda3/etc/profile.d/conda.sh
conda activate loki
cd /home/vivian/Desktop/runyangl/loki
export PYTHONUNBUFFERED=1
# Independent ledger/progress; original completed 500k state and archives retained.
exec python -m audit_incremental.extend_collection \
  --source-state audit_incremental/collection_state \
  --state-root audit_incremental/collection_state_1m \
  --target-candidates 1000000 --workers 32 \
  --progress-path run_logs/collection_1m_progress.json --run "$@"
