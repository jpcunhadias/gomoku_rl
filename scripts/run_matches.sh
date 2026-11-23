#!/bin/bash
# Play a list of arena matches in parallel, one single-threaded process per match.
#
#   scripts/run_matches.sh PAIRINGS_FILE RUN_DIR [JOBS]
#
# PAIRINGS_FILE has one match per line: NAME CANDIDATE BASELINE OPENINGS [ARENA OPTIONS...],
# where CANDIDATE and BASELINE are checkpoint paths or anchor names (see scripts/arena.py)
# and anything after OPENINGS is passed to scripts/arena.py as is (for example
# --candidate_value_scale 0.75). Lines starting with # are skipped. Each match writes RUN_DIR/results/NAME.json and adds one line to
# RUN_DIR/progress.log when it finishes. A match whose result file already exists is
# skipped, so an interrupted run can simply be started again.
#
# One thread per match on purpose: with one position per network call, a second thread makes
# a match only about 1.2x faster, so many single-threaded matches use the cores far better.
# Meant for a detached tmux session. Optional environment: SIMS (400), SEED (42).
set -euo pipefail

LIST=$1; RUN_DIR=$2; JOBS=${3:-12}
cd "$(dirname "$0")/.."
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RUN_DIR SIMS=${SIMS:-400} SEED=${SEED:-42}
mkdir -p "$RUN_DIR/results" "$RUN_DIR/logs"

one_match() {
  local name=$1 cand=$2 base=$3 openings=$4
  local extra=("${@:5}")
  local out="$RUN_DIR/results/$name.json"
  if [ -s "$out" ]; then
    echo "[$(date '+%F %T')] $name: already done, skipped" >> "$RUN_DIR/progress.log"
    return 0
  fi
  if ! .venv/bin/python scripts/arena.py --candidate "$cand" --baseline "$base" \
      --openings "$openings" --sims "$SIMS" --seed "$SEED" ${extra[@]+"${extra[@]}"} \
      --out "$out" --csv "$RUN_DIR/logs/$name.csv" > "$RUN_DIR/logs/$name.log" 2>&1; then
    echo "[$(date '+%F %T')] $name: FAILED (see logs/$name.log)" >> "$RUN_DIR/progress.log"
    return 0
  fi
  .venv/bin/python - "$out" "$name" >> "$RUN_DIR/progress.log" <<'PY'
import json, sys, time
r = json.load(open(sys.argv[1]))
print(f"[{time.strftime('%F %T')}] {sys.argv[2]}: score {r['score']:.3f} "
      f"[{r['score_ci95_lo']:.3f}, {r['score_ci95_hi']:.3f}] {r['verdict']} "
      f"(W{r['wins']} L{r['losses']} D{r['draws']})")
PY
}
export -f one_match

echo "[$(date '+%F %T')] start: $(grep -c -v '^#' "$LIST") matches, $JOBS at a time" >> "$RUN_DIR/progress.log"
grep -v '^#' "$LIST" | xargs -P "$JOBS" -L 1 bash -c 'one_match "$@"' _
echo "[$(date '+%F %T')] done" >> "$RUN_DIR/progress.log"
