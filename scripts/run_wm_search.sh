#!/usr/bin/env bash
# CMA-ES in the VAE latent space with the world model screening the candidates
# (latent_search.py --scorer wm), started exactly as the critic-screened arm5 runs (--like, same seeds):
#   wm_seedS     same number of candidates per simulated body as arm5, only the scorer differs
#   wm16_seedS   16 candidates per simulated body (screening by the world model is cheap)
# First, the latents of the ztest bodies (wm_train.py latents) so that they can join a refit.
#   bash scripts/run_wm_search.sh
# Environment: WM (metamorph/output/wm_data), LIKE (arm5), SEEDS ("0 1"), WIDE (16), DEVICE (cuda:0)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
OUT=$PWD/metamorph/output
WM=${WM:-$OUT/wm_data}
LIKE=${LIKE:-arm5}
SEEDS=${SEEDS:-"0 1"}
WIDE=${WIDE:-16}
DEVICE=${DEVICE:-cuda:0}
stage() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
if [[ -d $WM/wm/ztest && ! -f $WM/wm/ztest/latents.npz ]]; then
    "$LOKI_PYTHON" reproduction/wm_train.py latents --folder "$WM/wm/ztest" --scale-from "$WM" --device "$DEVICE" \
        2>&1 | grep -v -i warn | tail -n 1
fi
pids=()
for seed in $SEEDS; do
    for wide in 0 "$WIDE"; do
        name=wm${wide/#0/}_seed$seed
        extra=()
        [[ $wide != 0 ]] && extra=(--prescreen-override "$wide")
        "$LOKI_PYTHON" reproduction/latent_search.py run --reference "$OUT/critic40" --plan "$OUT/critic_plan" \
            --vae pretrained/vae_epoch191/model.pt --out "$OUT/latent_search/$name" \
            --like "$OUT/latent_search/${LIKE}_seed$seed" --scorer wm --wm "$WM" --seed "$seed" \
            --device "$DEVICE" "${extra[@]}" >> "$OUT/latent_search/$name.log" 2>&1 &
        pids+=($!)
        stage "started $name"
    done
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
"$LOKI_PYTHON" - "$OUT/latent_search" <<'PY' | tee "$OUT/latent_search/wm_search_summary.txt"
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
print("run              gens  simulated  best_search  final_top10  final_best  start")
for run in sorted(p for p in root.iterdir() if (p / "final.json").exists()):
    final = json.loads((run / "final.json").read_text())
    vals = [np.mean(b["final_returns"]) for b in final["bodies"] if b["final_returns"]]
    gens = [json.loads(l) for l in open(str(run / "generations.jsonl"))]
    sims = sum(g["simulated"] for g in gens)
    best = max((g["sim_best"] or -1e9) for g in gens)
    start = np.mean(final["start_returns"]) if final.get("start_returns") else float("nan")
    print("{:16s} {:5d} {:10d} {:12.1f} {:12.1f} {:11.1f} {:6.1f}".format(
        run.name, len(gens), sims, best, np.mean(vals) if vals else float("nan"), max(vals) if vals else float("nan"), start))
PY
stage "finished (a run failed: $fail)"
