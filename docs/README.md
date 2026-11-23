# Documentation

This directory is the source of truth for what's actually been done, found, and is still open.
If you're picking this project up cold — a future session, a different agent, or just yourself
after a break — read this file first.

## Structure

- **`CHANGELOG.md`** — consolidated history of all training cycles, in chronological order
- **`current/`** — active documentation for whatever's in progress right now
- **`archive/`** — closed-out investigations and completed cycles, kept for reference

## Status (2026-11-22)

**Where the project stands**

- The pipeline was audited and corrected on 2026-11-21 (next section), then run from scratch:
  3 seeds, 8 cycles of 400 self-play games each, at 400 simulations
  (`current/BASELINE_RUN.md`). This is the baseline everything else is compared against.
- **Every cycle improves on the one before it, in all three seeds.** In a full round robin the
  later cycle is clearly stronger in 27 of 28 pairings per seed and never weaker, with no
  circular results. The final models beat their own first cycle, the tactical bot and search
  without a network 100% of the time.
- **All 24 models sit on one rating scale** (random 0, search-only 89, tactical bot 246):
  the final models rate 1496, 1784 and 1737. Two seeds are level; one is 250 to 300 points
  behind, having stalled around its fourth cycle. Strength was still rising at cycle 8.
- **The value head learns to read the position from about the fourth cycle on** (it orders
  same-colour positions correctly about three times in four on games it never trained on), but
  it is overconfident. For the first three cycles it is at chance or worse.
- Nothing recorded before 2026-11-21 measures playing strength; see below.

**Where it stops for now**

The diagnosis of the agent is finished: it works, it improves every cycle, and the open
questions about it (training length, the value head, its overconfidence) have answers in
`current/BASELINE_RUN.md`. Nothing blocks using these models.

**The demo (first version, 2026-11-23)**

The project's original aim was a visual demo that explains the agent. A first version exists:
`make demo` opens a page with live play, the network's first guess next to what the search
visited, a replay of the search, the expected line, the value over the game, and the same
position seen by cycles 1, 4 and 8. It shows only numbers the move is actually chosen from,
and marks what the rules settle (one-move wins and blocks, and wins forced by a chain of
fours from the solver in `game/threats.py`), so the agent's view can be held against
something that is certainly true. See `current/EXPLAIN_DEMO.md`, which also lists what this
version leaves out.

The solver also gave the first concrete lead on why seed 1 is behind: on the same 150
positions its final model stops the opponent's forced win in 84, the other two in 143 and
128 (`current/BASELINE_RUN.md`).

**Attribution methods, scored (2026-11-23).** Five heatmap methods were scored against the
solver's answer key on 600 positions and four networks (`current/ATTRIBUTION_EVAL.md`), and the
page shows the best one with its measured score. The whole project is summarised in
`REPORT.md`.

The page also draws the search tree, growing with the replay (2026-11-23), which completes the
three demo steps agreed on 2026-11-23.

**What could come next** (none of it started)

1. Widening the answer key: threats built with open threes in the solver, and the attribution
   scoring repeated on the other two seeds and on the value head (`current/ATTRIBUTION_EVAL.md`,
   Limits).
2. Further tuning of the agent (tactical input planes, longer runs;
   `current/NEXT_IMPROVEMENTS_LITERATURE.md`). Only worth it if a stronger agent is needed.

**Tools added along the way**: `make anchors`, `make calibrate`, `scripts/run_baseline_seed.sh`
and `scripts/run_matches.sh` (runs), `scripts/summarise_matches.py` (tables and ratings),
`scripts/value_report.py` (value head), `scripts/learning_curve.py`, and
`--self_play_workers N` for self-play on several cores, `--candidate_value_scale` in the arena,
`make demo`.

## How the pipeline was corrected (2026-11-21)

**Everything from here down to "Workflow" describes work done before or during the correction.**
The write-ups it points to are in `archive/` now; only `current/BASELINE_RUN.md`,
`current/NEXT_IMPROVEMENTS_LITERATURE.md` and `current/EXPLAIN_DEMO.md` are live.
A full review
(`archive/PROJECT_REVIEW_2026-11-21.md`) found that MCTS selection used the wrong value sign:
it maximised each child's Q, which is stored from the opponent's point of view, so the search
steered towards the mover's worst moves. That has been true since the first MCTS commit. It is
now fixed (`mcts/tree_node.py`, with tactical tests in `tests/test_mcts_tactics.py`), but
**every checkpoint, buffer, arena result, sweep point, calibration number and XAI finding
described below was produced before the fix and is superseded until regenerated.** In the stored
Cycle 1 vs Cycle 2 games a win-in-one was available 98 times and played 6 times, so "Cycle 2
beat Cycle 1" recorded which agent ended up completing five while both searches tried not to —
not playing strength. The methodology findings below (arena symmetry, deterministic replays,
trajectory independence, held-out calibration) are properties of the tooling and still stand.
The review's self-play and training defects are fixed too: policy targets are now the untempered
root visit distribution (they were one-hot from ply 3), root noise is applied on every move (it
was ply 0 only), drawn games are stored, the stratified sampler labels each sample from the
sample itself, and config overrides that do not exist now stop the run instead of being ignored.
`configs/az_reference.py` is a plain-AlphaZero reference config and the default for every cycle;
the `phaseC_*` and `sweep_*` configs remain as the record of earlier runs. The arena is fixed as
well: games start from generated openings played once per colour (distinct by construction, no
evaluation noise needed), results are reported as a score with draws counted half and an
interval over opening pairs, fixed anchors (`random`, `tactical`, `search`) give every model a
reference point outside its own lineage, and `--stochastic_eval` now applies the epsilon it is
given. Training no longer runs a fixed number of steps
regardless of buffer size (the carried-over 15 x 60 steps would have been an estimated 20 passes
over a 200-game buffer, now that games are about 30 plies long):
length is set in passes over the data, a share of the *games* is held out, held-out policy and
value loss are printed every half pass next to the same metric on training data, training
stops when the held-out loss stalls, and positions are drawn with a random board symmetry.
`make calibrate CYCLE=N` measures how many passes a buffer actually supports. The models were
then regenerated on the server (status above). Four small local runs made on the way
(`archive/TRAINING_LENGTH_CALIBRATION.md`) concluded that the value head learns little; the
baseline run showed that was a matter of scale and of a measure that colour alone could
satisfy.

**The arena confound is fixed, and the rerun is complete (2026-08-31).** `scripts/arena.py`
used to hard-code the candidate to always get a c_puct search-time exploration bonus that the
baseline never got, regardless of which model was actually being tested — and the model under
test was always passed as candidate, in every comparison this project had ever run. That's
fixed (`--candidate_schedule`/`--baseline_schedule` both default `False`, so `make arena` is
fair by default), and all six affected comparisons have now been rerun under the fix. Result,
in short: **Layer 1 (Cycle 1 → Cycle 2) survived intact** (199-0-1, as decisive as before), but
**the tau/dirichlet sweep's headline conclusion did not** — three of its four supporting
comparisons reversed outcome or dissolved to an exact tie under the fix. Full numbers and
analysis: `archive/SWEEP_TAU_DIRICHLET.md`.

**Layer 1 (Cycle 1 → Cycle 2) direction is confirmed; its stated precision is not.** Two real
training generations exist: Cycle 1 (cold-start, trained on schedule bugs found and fixed) and
Cycle 2 (v4 exploration config). See `archive/CYCLE1_COLDSTART_MECHANISM.md` and
`archive/CYCLE2_V4_VALIDATION_AND_ARENA.md` for the mechanism findings; the headline arena
number itself was reconfirmed under the fixed, symmetric arena at 199 wins / 0 losses / 1 draw
for Cycle 2 (200 games, 800 sims).

**Read `archive/ARENA_TRAJECTORY_INDEPENDENCE.md` before citing that number's confidence
interval.** MCTS is deterministic after ply 1 (stochastic eval only randomizes plies 0-1), so
games sharing an early outcome are byte-identical, not independent trials. Directly confirmed at
real headline settings (800 sims): only 3/60 games in a check batch were genuinely distinct.
Every unique trajectory found — 10 across two checks — has Cycle 2 winning or drawing, so the
**direction** of this result is not in question. Its **Wilson 95% CI is a real overstatement of
precision**, likely true of every stochastic-eval arena number in this project's history, not
just this one. `scripts/arena.py` now reports the honest, deduped version automatically on every
future run. This is still the best-grounded single result in the project — genuinely more so
than the sweep — and the recommended basis for the XAI layer; just cite it as "decisively
stronger, direction robust across every noise draw observed" rather than "199-0-1, CI
[98.1%, 100%]."

**The value-head "overconfidence" scare is closed, and it was a false alarm.** Every calibration
check up to that point compared a model against *its own* training buffer — never a fair test.
`scripts/diagnose_value_head_holdout.py` (a real held-out split, first one in the project) showed
training actually *improves* held-out calibration. See `archive/VALUE_HEAD_CALIBRATION_INVESTIGATION.md`.
Caveat: that split is by sample, not by game, so positions from the same game land on both
sides; the held-out numbers are therefore optimistic, and a game-level split is still to do.
This check now also covers the **policy** head (KL to held-out targets, normalized entropy,
top-1 agreement) — it used to be value-only, an asymmetry in scrutiny that's now fixed too.

**Methodology bugs found and fixed, in the order discovered** (full story:
`archive/SWEEP_TAU_DIRICHLET.md`):
1. Sequential sweep cycle numbers collided with the buffer-seeding fallback (fixed with
   non-adjacent cycle ids).
2. Arena was fully deterministic (no `--stochastic_eval`, no opening variety) — every arena
   result was really 2 unique games replayed N times, not N independent trials. Fixed.
3. The entropy check pooled all plies into one misleading number, and Cycle 2's own buffer
   turned out to be a poor comparison baseline (25% inherited cold-start data from Cycle 1,
   quietly skewing its own ply 1/2 entropy readings). Fixed with a per-ply breakdown and a
   clean re-measured baseline.
4. Three pipeline soundness gaps: the test suite was writing real files into `checkpoints/`
   (a config field was believed to sandbox them; it was never read); "best checkpoint" was
   selected by training-set loss, which structurally can't detect overfitting; the held-out
   calibration check existed only as a script you had to remember to run. All three fixed.
5. **The arena schedule asymmetry described above** — found during a deliberate audit
   ("are we actually ready to trust these results"), not during normal development. Fixed.

**A deliberate soundness audit also verified two things that turned out fine, and closed a
test-coverage gap**:
- `train/augmentation.py`'s 6 symmetry transforms are correct — a dedicated test confirms
  state and policy stay aligned under every transform, and that all 6 are genuinely distinct
  (see `tests/test_augmentation.py`). This had never been tested before.
- A tautological self-play test (asserted `entropy >= 0`, true of any policy) was replaced
  with deterministic tests of the actual temperature→entropy mechanism
  (`tests/test_mcts_extended.py`), plus a regression test for the MCTS divide-by-zero fix
  below.

**The tau/dirichlet_epsilon sweep (Layer 2) is closed, parked as inconclusive.** The tau axis
had produced a very clean-looking result (4 points, each beating the previous decisively) —
that did not survive reconfirmation under the fixed arena. Under the fix: tau 0.75x (point 31)
now *beats* Cycle 2 (it used to lose outright); tau 1.25x (point 42) now *loses* to Cycle 2 (it
used to win outright); tau 1.5x (point 61) is now an exact tie against point 42 (it used to win
outright). Only one comparison in the whole axis reproduced identically (42 vs 50, 100-0-0 both
times). Point 44 (dirichlet 0.75x) was also rerun and is robustly weaker than the clean
baseline (0-100-0, no color dependence — the cleanest signal in the batch). Point 46 was never
rerun — it only has a `_last` checkpoint from before the original job was stopped mid-training,
not a `_best`, so it isn't rerunnable without finishing that training run first.

Several of the rerun results show total color determinism (100% win/loss or an exact split by
color) at only 50-100 games — read as non-transitive, high-variance matchups rather than a
smooth strength ordering, which a star-comparison design (each point vs. one shared reference)
at this sample size can't reliably resolve. **Recommendation: don't invest further in rescuing
this sweep** — a trustworthy ranking would need either many more games per comparison or a
round-robin design, and neither is worth doing right now. One loose end, optional and
non-blocking: 42 beats 50 100-0 but loses to Cycle 2, even though Cycle 2 and Cycle 50 share an
identical config — a direct 50-vs-2 rerun would resolve the apparent non-transitivity, but
nothing is gated on it. Full detail: `archive/SWEEP_TAU_DIRICHLET.md`.

**Code quality**: a full pass closed ~250 lint findings (most mechanical) and fixed a real
divide-by-zero in MCTS's visit-count normalization (silent NaN probabilities if every root
child ended up with 0 visits — now has a dedicated regression test) and a scattering of
`zip()` calls without `strict=` (verified safe to make strict — genuine invariant checks, not
just satisfying the linter). Remaining, left as documented debt: line-length and a handful of
`sys.path`-before-import lines in standalone debug scripts (a deliberate pattern, not a bug).

**The XAI layer has two passes, and a real cross-validated finding.** `archive/XAI_LAYER.md` —
Captum Integrated Gradients *and* SHAP GradientExplainer on the Cycle 1 vs Cycle 2 pair, using
real positions captured from actual games between the two checkpoints (arena.py's `play_one()`
gained a small, additive history-recording hook for this, since it never logged move sequences
before). Headline finding: **Cycle 2's value head shows lower agreement between the two
attribution methods than Cycle 1's does, consistently across every position category with more
than one example**. The XAI doc originally tied this to Cycle 2's value head being
"overconfident" (43.8% pre-tanh saturation vs Cycle 1's 10.5%, degraded Brier/ECE), but those
numbers were measured on each model's own training buffer; the held-out check described above
withdrew that diagnosis (training *improves* held-out Brier/ECE; only saturation stays high). So
the agreement gap stands on its own, and its link to calibration is an open question, not a
second confirming measurement. Also found, along the way: scaling the capture from 10 to 40 games surfaced
that only 7 were genuinely distinct trajectories — `play_one`'s stochastic eval only randomizes
plies 0-1, so MCTS is deterministic thereafter, meaning "N games" can overstate how many
independent trials actually exist. That follow-up has since been checked and confirmed at 800
sims (see the trajectory-independence paragraph above and
`archive/ARENA_TRAJECTORY_INDEPENDENCE.md`): no past result's direction changes, but past Wilson
CIs overstate precision. Not closed — see that doc's "Next steps."

**Still open / not started**:
- Further XAI scaling: more unique trajectories (especially draws, still n=1), a non-degenerate
  baseline for early-ply positions, and — if ever revisited — checking whether Cycle 2's high value-head
  saturation (the part of the calibration flag that survived) relates to the IG-vs-SHAP agreement gap found here.
- Whether widening `play_one`'s stochastic-eval window (beyond just plies 0-1) would produce
  genuinely more independent arena trials — see `archive/ARENA_TRAJECTORY_INDEPENDENCE.md`.
- DVC/MLflow backup wiring — the server's disk is still the only copy of everything. Parked
  since early in the project; worth revisiting given how much has been generated since.
- Optional, non-blocking: a direct 50-vs-2 arena rerun to resolve the apparent non-transitivity
  noted in the sweep rerun (42 > 50 but 2 > 42, while 2 and 50 share an identical config).
- Whether a properly-powered redesign of the tau/dirichlet sweep (more games, or round-robin
  instead of star-comparison) is worth doing at all, now that the original design's conclusions
  didn't survive — not decided; not currently planned.
- Why discounting value targets made calibration worse during the value-head investigation —
  found, reverted, never actually explained.

## Workflow

1. **During active work**: keep docs in `current/`
2. **Once it's done**: move the doc(s) to `archive/`, update `CHANGELOG.md` with a summary entry
3. **Starting something new**: add a new doc to `current/`

## Key tools worth knowing about

- `make debug CYCLE=N` — value/policy head checks, training smoke test, and (if a previous
  cycle's checkpoint exists) a held-out calibration check, all in one command.
- `debug/check_mcts_target_entropy.py --buffer <path>` — per-ply MCTS target entropy, not just
  a pooled number. Use this over eyeballing self-play debug logs; the per-ply breakdown has
  caught real, otherwise-invisible effects (see the sweep doc).
- `make calibrate CYCLE=N` — trains a throwaway model on the cycle's buffer for many passes
  and prints, per half pass, held-out loss, the same metric on training data, their gap, and
  (at 1, 2, 4, 8, 16 passes) the score against the `search` and `tactical` anchors. This is how
  `train_passes` should be chosen. Trust the anchor column over the loss columns.
- `scripts/diagnose_value_head_holdout.py [--quick]` — proper train/held-out split calibration
  check (by game, for buffers that record game ids); `--quick` for routine use, full mode (default) for one-off investigations comparing
  training configs.
- `make arena CANDIDATE_CYCLE=X BASELINE_CYCLE=Y` — 100 generated openings, each played once
  per colour, 400 sims. Cite the printed **score** (draws count half) and its interval over
  opening pairs; the run ends with a verdict depending on whether that interval excludes 50%.
  The "TRAJECTORY INDEPENDENCE CHECK" is still printed and should now read N/N distinct. The
  result JSON keeps every game's move list (`game_records`). The older noise-based protocol is
  still available (`--openings 0 --stochastic_eval --games N`) for reproducing past numbers.
- `make anchors CYCLE=N` — the cycle's model against `random`, `tactical` and `search` (same
  MCTS and budget, no network). Run this for every cycle: a model that does not beat `search`
  has a network that adds nothing, and one that loses to `tactical` is missing one-ply tactics.
