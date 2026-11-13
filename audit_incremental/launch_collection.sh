#!/usr/bin/env bash
set -euo pipefail
source /home/vivian/miniconda3/etc/profile.d/conda.sh
conda activate loki
cd /home/vivian/Desktop/runyangl/loki
export PYTHONUNBUFFERED=1
python -m audit_incremental.collect --target-candidates 500000 --workers 32
test -f audit_incremental/collection_state/collection_complete.json
# Preserve the earlier archive request, but package the entire UNSCREENED set.
python -m audit_incremental.pack_collection
