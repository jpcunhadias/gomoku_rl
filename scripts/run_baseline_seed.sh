#!/bin/bash
# Run several self-play cycles for one seed, start to finish, with evaluation after each.
#
#   scripts/run_baseline_seed.sh SEED BASE N_CYCLES GAMES RUN_DIR
#
# Cycles are numbered BASE+1 .. BASE+N_CYCLES, so seeds must use bases far enough apart that
# their ranges never touch (e.g. 100, 200, 300): a cycle continues from the cycle before it.
# Meant to be started in a detached tmux session, one per seed. CPU-only on purpose: with one
# position per network call the GPU is no faster, and several seeds can share the cores.
#
# After each cycle: the anchors, the arena against the previous cycle, and a learning-curve
# check of whether the value head can pick winners on held-out games of that cycle.
# Everything a step prints goes to RUN_DIR/seedSEED/; progress.log has one line per step.
#
# Optional environment: THREADS (4), ANCHOR_OPENINGS (30), ARENA_OPENINGS (50),
# CURVE_HOLDOUT (100), CURVE_SIZE (GAMES - CURVE_HOLDOUT), SP_EXTRA, EVAL_EXTRA, CURVE_EXTRA.
# To give one seed the whole machine instead of running seeds side by side, pass
# SP_EXTRA="--self_play_workers 12" (see the README): self-play then uses that many cores.
# The evaluation steps here still run one match at a time; scripts/run_matches.sh is the
# way to run those side by side.
set -euo pipefail

SEED=$1; BASE=$2; N_CYCLES=$3; GAMES=$4; RUN_DIR=$5
THREADS=${THREADS:-4}
ANCHOR_OPENINGS=${ANCHOR_OPENINGS:-30}
ARENA_OPENINGS=${ARENA_OPENINGS:-50}
CURVE_HOLDOUT=${CURVE_HOLDOUT:-100}
CURVE_SIZE=${CURVE_SIZE:-$((GAMES - CURVE_HOLDOUT))}

cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH=. UV_NO_SYNC=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
LOG="$RUN_DIR/seed$SEED"
mkdir -p "$LOG"

note() { echo "[$(date '+%F %T')] seed $SEED $*" | tee -a "$LOG/progress.log"; }

summarise() {  # print score, interval and verdict of each arena result file given
  uv run python - "$@" <<'PY'
import json, os, sys
for path in sys.argv[1:]:
    if not os.path.exists(path):
        print(f"    {os.path.basename(path)}: missing"); continue
    r = json.load(open(path))
    print(f"    {os.path.basename(path)}: score {r['score']:.3f} "
          f"[{r['score_ci95_lo']:.3f}, {r['score_ci95_hi']:.3f}] {r['verdict']} "
          f"(W{r['wins']} L{r['losses']} D{r['draws']})")
PY
}

note "start: cycles $((BASE + 1))..$((BASE + N_CYCLES)), $GAMES games each, $THREADS threads"
for i in $(seq 1 "$N_CYCLES"); do
  C=$((BASE + i)); P=$((C - 1))

  note "cycle $C: self-play"
  make self-play CYCLE=$C ARGS="--seed $SEED --num_self_play_games $GAMES ${SP_EXTRA:-}" \
    > "$LOG/c${C}_selfplay.log" 2>&1
  grep -E "Buffer filled|took" "$LOG/c${C}_selfplay.log" | sed 's/^.*INFO - /    /' | tee -a "$LOG/progress.log"

  note "cycle $C: train"
  make train CYCLE=$C ARGS="--seed $SEED" > "$LOG/c${C}_train.log" 2>&1
  grep -E "Held out|Early stopping|Restored|Training complete" "$LOG/c${C}_train.log" \
    | sed 's/^/    /' | tee -a "$LOG/progress.log"

  note "cycle $C: anchors"
  make anchors CYCLE=$C ARGS="--openings $ANCHOR_OPENINGS ${EVAL_EXTRA:-}" > "$LOG/c${C}_anchors.log" 2>&1
  summarise checkpoints/arena/arena_c${C}_vs_{random,tactical,search}.json | tee -a "$LOG/progress.log"

  if [ "$i" -gt 1 ]; then
    note "cycle $C: arena vs cycle $P"
    make arena CANDIDATE_CYCLE=$C BASELINE_CYCLE=$P ARGS="--openings $ARENA_OPENINGS ${EVAL_EXTRA:-}" \
      > "$LOG/c${C}_arena.log" 2>&1
    summarise checkpoints/arena/arena_c${C}_vs_c${P}.json | tee -a "$LOG/progress.log"
  fi

  # Diagnostic only, so a failure here must not stop the run.
  note "cycle $C: value signal in this cycle's games"
  REF=""; [ "$i" -gt 1 ] && REF="--reference_checkpoint checkpoints/models/c1_cycle${P}_last.pth"
  uv run python scripts/learning_curve.py --buffer checkpoints/buffers/replay_c1_cycle${C}.pkl \
      --cycle $C --sizes "$CURVE_SIZE" --holdout_games "$CURVE_HOLDOUT" --max_passes 6 --anchors "" \
      --seed "$SEED" $REF ${CURVE_EXTRA:-} --out "$LOG/c${C}_learning_curve.json" \
      > "$LOG/c${C}_learning_curve.log" 2>&1 \
    && grep -E "reference model|^ +[0-9]+ +[0-9]+ |Always backing" "$LOG/c${C}_learning_curve.log" \
       | sed 's/^/    /' | tee -a "$LOG/progress.log" \
    || note "cycle $C: learning-curve step failed (see c${C}_learning_curve.log)"
done

FIRST=$((BASE + 1)); LAST=$((BASE + N_CYCLES))
if [ "$N_CYCLES" -gt 2 ]; then
  note "final: arena cycle $LAST vs cycle $FIRST"
  make arena CANDIDATE_CYCLE=$LAST BASELINE_CYCLE=$FIRST ARGS="--openings $ARENA_OPENINGS ${EVAL_EXTRA:-}" \
    > "$LOG/final_arena.log" 2>&1
  summarise checkpoints/arena/arena_c${LAST}_vs_c${FIRST}.json | tee -a "$LOG/progress.log"
fi
note "done"
