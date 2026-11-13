#!/usr/bin/env bash
set -euo pipefail
source /home/vivian/miniconda3/etc/profile.d/conda.sh
conda activate loki
cd /home/vivian/Desktop/runyangl/loki
export PYTHONUNBUFFERED=1

# Independent ledger; reuse every one of the preserved initial 500k bodies.
python -m audit_incremental.extend_collection \
  --source-state audit_incremental/collection_state \
  --state-root audit_incremental/collection_state_1m \
  --target-candidates 1000000 --workers 32 \
  --progress-path run_logs/collection_1m_progress.json --run

# All one million nodes participate in the exact official similarity graph.
python -m audit_incremental.official_filter \
  --collection-state audit_incremental/collection_state_1m \
  --state-root audit_incremental/official_1m_state \
  --expected-candidates 1000000 --target-selected 500000 --workers 32 \
  --progress-path run_logs/official_filter_progress.json

# Independent archive names preserve the earlier unscreened 500k archive.
python -m audit_incremental.pack_collection \
  --official-selection --state-root audit_incremental/official_1m_state \
  --pack-name official_1m_selected_500k --archive ../webdataset_official_500k.tar
