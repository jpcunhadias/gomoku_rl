# Baseline run on the server (2026-11-21)

**Status**: finished. All three seeds completed all eight cycles in 9 to 11 hours, with no
errors. This is the first valid evidence in the project that a training cycle improves the
model, and all three seeds agree.

## Results

Scores are for the cycle's model, draws counting half, with the 95% interval over opening
pairs. Anchors: 30 paired openings. Previous cycle: 50 paired openings. 400 simulations
throughout. Every game in every match was a distinct move sequence.

**Each cycle against the one before it**

| Cycle | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 2 vs 1 | 0.94 [0.84, 0.98] | 0.94 [0.84, 0.98] | 0.90 [0.79, 0.96] |
| 3 vs 2 | 0.77 [0.64, 0.86] | 0.94 [0.84, 0.98] | 0.82 [0.69, 0.90] |
| 4 vs 3 | 0.56 [0.43, 0.69] * | 0.96 [0.87, 0.99] | 0.81 [0.68, 0.89] |
| 5 vs 4 | 0.81 [0.68, 0.89] | 0.72 [0.59, 0.83] | 0.80 [0.67, 0.89] |
| 6 vs 5 | 0.83 [0.70, 0.91] | 0.68 [0.54, 0.79] | 0.73 [0.60, 0.84] |
| 7 vs 6 | 0.93 [0.82, 0.97] | 0.63 [0.49, 0.75] * | 0.60 [0.46, 0.72] * |
| 8 vs 7 | 0.73 [0.60, 0.84] | 0.72 [0.59, 0.83] | 0.71 [0.58, 0.82] |
| **8 vs 1** | **1.00 [0.93, 1.00]** | **1.00 [0.93, 1.00]** | **1.00 [0.93, 1.00]** |

\* not separated from 0.5. The other 18 of 21 are "candidate stronger"; none went the other
way. The last cycle beat the first 100-0-0 in every seed.

**Against the fixed anchors**

| Cycle | vs tactical (seeds 1 / 2 / 3) | vs search (seeds 1 / 2 / 3) |
|---|---|---|
| 1 | 0.78 / 0.57 / 0.70 | 0.95 / 0.82 / 0.94 |
| 2 | 1.00 / 0.97 / 0.97 | 1.00 / 1.00 / 1.00 |
| 3 to 8 | 1.00 (one cycle at 0.99) | 1.00 |

The anchors are beaten outright from the second or third cycle on, so they stop telling
cycles apart. They did their job as a floor; ranking later cycles needs something stronger.

**How the games changed**

| Cycle | Plies per self-play game (seeds 1 / 2 / 3) | Draws in the 100-game match vs the previous cycle |
|---|---|---|
| 1 | 34 / 33 / 33 | |
| 2 | 16 / 24 / 21 | 0 / 0 / 0 |
| 4 | 12 / 13 / 14 | 1 / 1 / 0 |
| 6 | 15 / 17 / 13 | 0 / 8 / 7 |
| 7 | 13 / 19 / 21 | 2 / 20 / 20 |
| 8 | 15 / 27 / 27 | 3 / 41 / 43 |

Games first get short as the models learn to win quickly, then in seeds 2 and 3 get longer
again with many draws. This game is a proven draw under perfect play, so more draws between
stronger models is what improvement should look like. Seed 1 had not reached that stage by
cycle 8.

**Value head**

Measured with `scripts/value_report.py`: each cycle's model on the *next* cycle's 400 games,
which it generated but never trained on, so nothing is held out and nothing is memorised.
Two measures that knowing the colour to move cannot satisfy and that count draws
(`train/value_metrics.py`): **concordance**, how often the head gives the higher value to the
better-ending of two positions with the same colour to move (0.50 is a coin flip), and
**skill**, the share of the colour-only predictor's squared error that the head removes (0 is
no better than knowing the colour, below 0 is worse).

| Games of cycle | Concordance (seeds 1 / 2 / 3) | Skill over colour (seeds 1 / 2 / 3) |
|---|---|---|
| 2 | 0.66 / 0.42 / 0.52 | 0.08 / -0.22 / -0.12 |
| 3 | 0.62 / 0.58 / 0.55 | -0.07 / -0.09 / -0.07 |
| 4 | 0.78 / 0.74 / 0.75 | 0.12 / -0.04 / 0.17 |
| 5 | 0.67 / 0.74 / 0.69 | -0.25 / 0.14 / 0.07 |
| 6 | 0.68 / 0.73 / 0.77 | -0.07 / 0.09 / 0.18 |
| 7 | 0.70 / 0.75 / 0.75 | 0.12 / 0.11 / 0.12 |
| 8 | 0.79 / 0.79 / 0.75 | 0.14 / 0.15 / 0.17 |

Intervals from resampling games are about +-0.04 on concordance and +-0.07 on skill; the full
table with them is in `value_report_previous_model.json` next to the run's logs.

- **The value head does learn to read the position.** In the first cycles it cannot order
  two same-colour positions any better than chance (one seed is below chance). From the
  games of cycle 4 on, all three seeds sit at 0.67 to 0.79, with intervals far from 0.50.
- **It ranks much better than it calibrates.** Skill stays small, around 0.1 to 0.18 in the
  last cycles, and is negative in several early ones: the head is then confidently wrong
  often enough to be worse than a predictor that only knows the colour.
- The earlier "winner picked" figure could show none of this: it matched the colour-only
  figure in nearly every cycle (for example 0.86 against 0.86), because one colour, Black,
  wins most decisive self-play games (for example 357 to 43 in seed 1's cycle 3), and it
  leaves draws out (82 and 75 of 400 self-play games in the last cycle of seeds 2 and 3).

**Training length**

Early stopping ended training anywhere between 0.5 and 6 passes, with no pattern across
cycles or seeds. The one cycle that stopped after half a pass still beat its predecessor
(0.81). The first cycle always ran to the 6-pass cap.

## Round robin and one rating scale (2026-11-22)

Every pair of cycles within a seed that had not already met played 100 games, and the three
final models played each other over 200 (`scripts/run_matches.sh`, 63 matches, 79 minutes with
16 single-threaded matches side by side). `scripts/summarise_matches.py` then fitted one rating
to all 159 matches and 13,320 games at once. Ratings are Elo-style with the random player at
0: 400 points is roughly ten-to-one odds.

| Cycle | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 1 | 350 | 348 | 410 |
| 2 | 636 | 691 | 710 |
| 3 | 777 | 990 | 929 |
| 4 | 807 | 1285 | 1140 |
| 5 | 993 | 1412 | 1360 |
| 6 | 1191 | 1521 | 1517 |
| 7 | 1429 | 1610 | 1576 |
| 8 | 1496 | 1784 | 1737 |

For scale: search without a network 89, the tactical bot 246. Intervals from resampling
openings are about +-40 points.

- **The ordering inside each seed is clean.** Of 28 pairings per seed the later cycle is
  clearly stronger in 27 and not separated in 1, in every seed. No later cycle is ever
  clearly weaker, and there is no circular triple (A beats B beats C beats A) anywhere.
- **The final models are not equal.** Seed 2 against seed 3 is not separated (0.56 [0.46,
  0.65], 75-51 with 74 draws). Seed 1 loses heavily to both: 0.09 against seed 2 (8-174-18)
  and 0.17 against seed 3 (19-153-28). On the rating scale it finishes 250 to 300 points
  behind, about where the other two were after cycle 6.
- **Seed 1 fell behind at cycle 4** (777 to 807 while the others gained 200 to 300) and never
  made it up. That is the cycle before the one where its value head was at its most
  overconfident (half its values beyond +-0.9, skill -0.25; see the value-head table above).
  One seed is not evidence of a cause, but it is the first link between that symptom and
  playing strength.
- **Strength was still rising when the run stopped.** The last cycle added 67 to 174 points
  depending on the seed. Eight cycles are not a plateau.

The rating differences between a seed's later cycles come from direct matches and are well
determined. The link *between* seeds rests on the three final-model matches and on the anchors,
which only the first cycles do not beat outright, so cross-seed gaps are rougher than the
intervals suggest.

## Does the value head's overconfidence cost strength? (2026-11-22)

Each final model played itself over 100 openings (200 games), with one side multiplying its
network's value by a factor inside the search (`--candidate_value_scale`). Below 1 the search
trusts the value head less against the policy prior and against wins and losses it finds
itself. Score is for the side with the scaled value.

| Value scaled by | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 0.50 | 0.60 [0.51, 0.69] | 0.51 [0.42, 0.61] | 0.48 [0.38, 0.57] |
| 0.75 | 0.57 [0.47, 0.66] | 0.49 [0.40, 0.59] | 0.51 [0.41, 0.60] |
| 1.25 | 0.46 [0.36, 0.55] | 0.50 [0.40, 0.59] | 0.46 [0.37, 0.56] |

- **For the two strong seeds it makes no difference.** All six results sit at 0.5, and about
  two thirds of those games are draws.
- **For seed 1, the weak one, trusting the value less helps a little**, and in order: 0.46,
  0.57, 0.60 as the scale goes from 1.25 to 0.50. Only the last is separated from 0.5, and
  only just, among nine comparisons, so this is suggestive and no more.
- **It does not explain why seed 1 is behind.** A score of 0.60 is worth about 70 rating
  points; seed 1 trails the others by 250 to 300. Whatever held it back is in what it learned
  over the cycles, not in how much its final search trusts the value.
- Scaling the value is close to changing the exploration constant, so the flat result for
  seeds 2 and 3 also says that constant is not badly set for them.

Not tested: the same thing on mid-run models, where seed 1's value head was at its most
overconfident (cycles 4 and 5).

## A lead on seed 1: it does not defend (2026-11-23)

With the forced-win solver (`game/threats.py`, `docs/current/EXPLAIN_DEMO.md`), every move the
final models made in the rating matches was checked against what the rules settle. Share of
positions where the opponent could force a win with fours and the model's move did not stop
it: seed 2 5.0% (of 1411), seed 3 9.8% (of 1241), **seed 1 30.9% (of 927)**. On taking its own
forced wins seed 1 is also the worst, but by less (8.1% against 4.2 and 5.8%).

Those counts are on the positions each model's own games produced. On the **same** positions
the gap holds: 150 positions drawn from all three models' games, where a forced win with fours
is coming and at least one move stops it, searched by each final model at 400 simulations
from an empty tree (`tactics_by_stage_probe.py --models 108,208,308 --kinds defend,forced_win
--per-kind 150`):

| Final model | Stops it (of 150) | First guess alone stops it | Starts its own forced win (of 150) |
|---|---|---|---|
| Seed 2 | 143 | 117 | 149 |
| Seed 3 | 128 | 94 | 147 |
| Seed 1 | 84 | 65 | 136 |

So seed 1's final model is much weaker at defence than at attack, and much weaker at
defence than the other two, and the order matches the ratings. That fits its games ending
quickly while the other seeds' had turned into long draws. It is a strong lead, not yet a
proof that defence is what costs it the points; nor does it say why one seed learned defence
later than the others.

## What this does and does not show

- **Shown, in three seeds out of three**: the corrected pipeline improves from cycle to cycle,
  and eight cycles of 400 games produce a model that never loses to its first cycle, to the
  tactical bot or to search without a network.
- **Not shown**: how strong the final models are in absolute terms. Everything is measured
  against weaker versions and weak anchors, at the same 400 simulations used in training.
- **Shown**: the value head goes from no reading of the position to ordering same-colour
  positions correctly about three times in four, in all three seeds. Its calibration is weak.
- **Not shown**: which settings matter. This is one configuration.
- **Seeds differ in pace**, not direction: seed 1 was still winning quickly at cycle 8 while
  seeds 2 and 3 had moved on to long, drawn games - and seed 1's final model is clearly the
  weakest of the three (round robin above).

## Follow-ups this run points to

1. ~~A stronger yardstick.~~ Done: the round robin above. The run's own checkpoints are now
   a rated ladder that any new model can be placed on.
2. ~~A value-head measure that is not saturated by colour and counts draws.~~ Done, see
   above. Open from it: why skill is so much weaker than concordance (calibration), and how
   early in a game the reading starts.
3. ~~Compare the three final models with each other.~~ Done, see above: two are level, one
   is far behind. Any comparison of two configurations therefore needs several seeds each.
4. Then one change at a time against this baseline (`NEXT_IMPROVEMENTS_LITERATURE.md`).

A copy of the logs and result files, including the round robin, is on the Mac under
`checkpoints/server_baseline_2026-11-21/` (gitignored). Models and buffers (1.3 GB) exist only
on the server.

## What was run

- Code: `main` at `a6380a8`, reference config (`configs/az_reference.py`), nothing overridden
  except the seed and the number of games.
- **3 seeds, 8 cycles each, 400 self-play games per cycle, 400 simulations per move**: 3,200
  games per seed. The smallest published claim for this game is 2,000-3,000 games at 400
  simulations (`NEXT_IMPROVEMENTS_LITERATURE.md`).
- Each seed is one process, CPU only with 4 threads. With one position per network call the
  GPU was no faster (about 12-13 seconds per game either way), and three seeds fit on the
  cores at once.
- Cycle numbers: seed 1 uses 101-108, seed 2 uses 201-208, seed 3 uses 301-308. A cycle
  continues from the one before it, so the ranges must not touch.
- Duration: the first cycle took about 2 hours per seed; later cycles were faster because
  games got shorter. Seeds 1, 2 and 3 finished after about 9, 11.3 and 10.7 hours.

After each cycle, `scripts/run_baseline_seed.sh` runs:

1. `make anchors` with 30 paired openings: the model against `random`, `tactical`, `search`.
2. `make arena` against the previous cycle, 50 paired openings (from the second cycle on).
3. `scripts/learning_curve.py` on that cycle's own games (100 held out, a fresh model trained
   on the other 300): whether a value head can pick winners on held-out games, next to the
   colour-only baseline. From the second cycle on it also scores the previous cycle's model -
   the one that generated the games but never trained on them - on the same held-out games.

At the end, the last cycle plays the first.

## Where things are

On the server (`ssh home`), repo at `~/projects/gomoku_rl`:

- It ran in tmux sessions `baseline_s1`, `baseline_s2`, `baseline_s3`, which ended with the run.
- `~/projects/gomoku_rl_runs/baseline_2026-11-21/seed{1,2,3}/progress.log`: one line per step,
  with the scores as they come in. Full output of each step is next to it.
- Models, buffers and arena results under `checkpoints/` as usual.
- Everything from before the fixes was moved to
  `~/projects/gomoku_rl_archive/pre_fix_2026-11-21/`, not deleted.

## What to read from it

Per cycle and per seed:

- **Anchors**: does the model beat `search` (the network adds something) and `tactical`?
- **Arena vs the previous cycle**: `candidate stronger`, `baseline stronger` or `not separated`.
- **Value signal**: winner picked on held-out games against the colour-only baseline.

Across seeds: whether the three agree. A result that shows in one seed and not the others is
not a result. The local runs already showed single models varying a lot.

## Known limits of this run

- Self-play and evaluation use the same 400 simulations; nothing here says how strength
  depends on the search budget.
- The first cycle of each seed starts from a random network, so its value head has little to
  learn from (`../archive/TRAINING_LENGTH_CALIBRATION.md`).
- Early stopping holds out 10% of the games in each buffer, and that buffer includes positions
  carried over from the previous cycle.
- The server could not fetch from GitHub (the repo is private and the server has no login), so
  the code was copied over as a git bundle. `scripts/run_baseline_seed.sh` is on the server as
  an untracked file until it reaches `main`.
