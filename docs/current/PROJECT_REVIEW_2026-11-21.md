# Technical and scientific review of `gomoku_rl` (2026-11-21)

**Scope**: read-only review of the repository at commit `9250355`. Nothing in the repo was
modified to produce it. What was run: the test suite (67 passed, 1 skipped), ruff, mypy, and
four small probe scripts that import the repo's code. No training or arena was run.
Checkpoints live on the server, so claims about trained models rest on the 7 distinct games
stored locally in `checkpoints/xai/games.json`.

**Reproducing the evidence** (from the project root; each prints the numbers quoted below):

```bash
PYTHONPATH=. uv run python debug/review_probes/mcts_sign_probe.py      # finding 1, section 1 table
PYTHONPATH=. uv run python debug/review_probes/stored_games_probe.py   # missed wins in real games
PYTHONPATH=. uv run python debug/review_probes/pipeline_probe.py       # findings 2-6
uv run python debug/review_probes/xai_agreement_probe.py               # section 4, XAI numbers
```

The second and fourth read `checkpoints/xai/`, which is gitignored, so they need those files
present (or a path passed as the first argument).

**Update**: finding 1 (the value sign) has since been fixed in `mcts/tree_node.py`, with
tactical tests in `tests/test_mcts_tactics.py`. After the fix, the "repo MCTS" row of
`mcts_sign_probe.py` matches the "negated-Q" row. Findings 2-5 and 9 (policy targets, root
noise, draws, sampler labels, label remap) are fixed as well, with tests in
`tests/test_self_play_targets.py`; `pipeline_probe.py` now prints the fixed behaviour for its
items 2-4. Findings 6, 7 and 12 (arena epsilon, score reporting and evaluated checkpoint,
baseline evaluator signs) are fixed too, together with recommendations 2 and 4 (fixed anchors,
opening book); tests are in `tests/test_arena_openings.py`. Finding 8 (hold-out by game) and
the symmetry part of finding 13 are fixed, and training length is now set in passes with early
stopping (`tests/test_training_length.py`). Still open: findings 10 and 11, the rest of 13, and
regenerating the models. The text below describes the code as reviewed.

## 1. Executive summary

**The search optimises the wrong sign, so no existing result measures Gomoku playing strength.**
MCTS selection maximises the child's Q, but Q is stored from the child's side-to-move
perspective. Each player therefore steers towards the moves that are worst for itself. This has
been in the code since the first MCTS commit (`37cd3d1`), so every checkpoint, buffer, arena,
sweep, calibration and XAI result was produced under it.

Evidence from the probes:

| Check | Repo MCTS | Same code with `-child.Q` |
|---|---|---|
| Win-in-one position, 800 sims, uniform priors | winning move gets 1 of 799 visits (rank 55 of 56) | 775 of 799 visits (rank 1) |
| 20 games vs a uniformly random player, 200 sims | 0 wins, 20 losses | 20 wins, 0 losses |

The stored Cycle 1 vs Cycle 2 games (`checkpoints/xai/games.json`, 7 distinct trajectories) show
the same behaviour from the trained models:

- A win-in-one was available 98 times and played 6 times.
- A single immediate opponent threat was faced 19 times and blocked 0 times.
- Games last 43-64 plies; in two of the six decisive games the "winner" completed five on the
  last empty square.

So "Cycle 2 beat Cycle 1 199-0-1" records which agent ends up completing five when both searches
are trying not to. The direction is reproducible; its reading as "stronger at Gomoku" is not
supported.

**What is sound:** the engineering discipline and the self-audit culture. The arena-symmetry,
determinism and trajectory-independence findings are real methodology results and survive this.
The docs are unusually honest about what was and wasn't established.

**Overall:** a careful evaluation harness around a broken learner. The fix is one line; the cost
is regenerating everything downstream.

## 2. Current status

| State | Components |
|---|---|
| Implemented | Game rules, PUCT MCTS with tree reuse, dual-head ResNet, cycle-based self-play/train/arena pipeline, per-cycle config and metadata, held-out calibration script, trajectory dedupe in arena, IG and SHAP attribution script |
| Implemented but defective | MCTS value sign, policy targets, root noise, draw handling, stratified sampler, arena noise epsilon (details in section 3) |
| Dead or unreachable | `c_puct_schedule` in self-play (forced off at `train/self_play.py:434`), `dirichlet_epsilon`, `c_puct_early`, opening-memory knobs, eval vs pure MCTS (`eval_every=200` exceeds epochs), RAVE |
| Missing | Tactical tests, external baseline anchors, opening book, multi-seed runs, game-level splits, artifact backup, CI and pre-commit config, working mypy (it aborts on a duplicate-module error) |

**Doc vs code discrepancies:**

- Docs quote arena root epsilon 0.12; the code applies 0.30.
- `configs/phaseC_c2.py:15-37` records tuning `c_puct_schedule` and non-root Dirichlet epsilon;
  neither reaches self-play.
- The entropy docs say late plies "collapse once the model has real signal"; they are one-hot by
  construction.

## 3. Technical findings, by severity

The first six were confirmed by probe; the rest by reading only.

| # | Severity | Finding | Location | Fix |
|---|---|---|---|---|
| 1 | Critical | Selection maximises `child.Q`, which is the opponent's value | `mcts/tree_node.py:82`, backup at `:109-112`, leaf value at `mcts/mcts.py:90-100` | Use `-child.Q` in selection, or back up `-value` into the leaf |
| 2 | High | Stored policy target is the temperature-transformed distribution; with tau = 0 after ply 2 it is exactly one-hot (38 of 38 plies in a probe game) | `train/self_play.py:136-151`, `:365`; `mcts/mcts.py:155-159` | Store normalised visit counts as the target; apply temperature only to move sampling |
| 3 | High | Root Dirichlet noise is applied once per game, at ply 0 only | `train/self_play.py:127`; `mcts/mcts.py:124-134` | Apply at every root, as in AlphaZero |
| 4 | High | Drawn games contribute zero samples (deliberate, per the docs) | `train/diversity_manager.py:42-44`, `:77` | Admit draws; the value head never sees z = 0 |
| 5 | High | Stratified sampler labels are at chance (24.4% match) because the trainer shuffles the buffer for the hold-out split while the sampler assumes JSONL order | `train/train_loop.py:68-76`; `train/stratified_sampler.py:55-71`; also the seeding shuffle at `train/self_play.py:470-475` | Store bucket metadata with each sample |
| 6 | Medium | Arena sets `dirichlet_epsilon`, but the player reads `dirichlet_epsilon_root` (default 0.30) at move 0; the JSON still records 0.12 | `scripts/arena.py:192-198`, `:485`; `game/player.py:76`, `:121-123` | Set the root field; log the value actually used |
| 7 | Medium | Win rate is over decisive games only, so 100-0-100 reports as 100%; arena evaluates `_best` while the next cycle continues from `_last`; `c_puct` hard-coded | `scripts/arena.py:452-455`, `:64`; `Makefile:23-24` | Report (W + 0.5·D)/N; evaluate the checkpoint that generates data |
| 8 | Medium | Hold-out split is by sample, so same-game positions and augmented copies share an outcome across the split; "best" uses value loss only | `train/train_loop.py:69-73`, `:305-314`; `scripts/diagnose_value_head_holdout.py:40-50` | Split by game |
| 9 | Medium | Legacy label remap shifts any batch whose targets fall in {0, 1, 2} by -1; rare, but silent | `train/train_loop.py:182-183`, `:199-200` | Delete it |
| 10 | Medium | The entropy check skips one-hot targets, so the "0.45-0.65 band" was measured on roughly three early plies per game plus seeded data | `debug/check_mcts_target_entropy.py:93-98` | Report the share of one-hot targets; redefine after fix 2 |
| 11 | Low | One seed (12345) in every config; `PYTHONHASHSEED` is set after start-up, so `hash()` keys differ between processes; re-running `make train` resumes from its own `_last` | `utils/seeding.py:22`; `train/canonicalize.py:31`; `cli/train/train_loop_main.py:76-77` | Multiple seeds; `hashlib`; explicit resume flag |
| 12 | Low | Pure-MCTS baseline evaluator has its own sign errors (currently unreachable) | `mcts/evaluators.py:77-79`, `:118-124` | Fix before using it as an anchor |
| 13 | Low | 6 of 8 board symmetries, applied once at insertion with 50% identity; value head is a linear readout; batch-1 inference and per-node legal-move recomputation | `train/augmentation.py:26-51`; `model/policy_value_net.py:52-53`; `mcts/mcts.py:61-65` | Full symmetry group at sample time; batched leaf evaluation |

The test suite passes because nothing in it checks play. `tests/test_mcts_extended.py:84-126`
pins the storage convention, not that search prefers a winning move.

## 4. Scientific assessment

**Demonstrated:**

- The arena's schedule asymmetry.
- That deterministic evaluation replays two games.
- That only about 5% of noisy-opening games are distinct at 800 sims.

These are properties of the protocol and hold regardless of the sign bug.

**Reasonable hypothesis, not yet tested here:** a random-init network gives PUCT nothing to
concentrate on. This is consistent with Rosin's PUCB analysis and the warm-start literature.

**Not supported by current evidence:**

- Cycle 2 is stronger at Gomoku than Cycle 1.
- Any tau or Dirichlet effect. Besides the sign bug, tau changes target sharpness and move
  sampling together (finding 2), the Dirichlet axis varied one live number (finding 3), and each
  point is one seed.
- "Clean small buffer beats larger mixed buffer". The docs already note it conflicts with a
  later result.
- "Calibration and strength move in opposite directions". Strength was not measured, and the
  value head is trained only on decisive games.
- The XAI finding. Three reasons:
  - SHAP's `GradientExplainer` is expected gradients, so the comparison is zero-baseline IG
    against data-baseline IG, and a gap is a baseline effect by construction.
  - Cycle 2's value outputs on the midgame positions are saturated (-1.00, 0.93, 0.99, -0.95,
    -0.99, -1.00), and the attribution target is the post-tanh output.
  - Per position, Cycle 1 has the higher agreement in 6 of 6 midgame cases but only 3 of 5
    pre-winning-move cases, with 50 SHAP samples and no noise estimate.

## 5. Research comparison

| Aspect | This project | Established practice |
|---|---|---|
| Policy target | Temperature-sharpened, one-hot after ply 2 | Normalised visit counts (AlphaZero; KataGo adds target pruning) |
| Root noise | Ply 0 only | Every move's root (Silver et al. 2017) |
| Draws | Excluded | Trained on; the (8,8,5) game is a proven draw (Hsu et al. 2018, 2020) |
| Data per cycle | 100-200 games | The common 8x8 reference implementation suggests 2000-3000 games (junxiaosong) |
| Evaluation diversity | Noise at plies 0-1 | Temperature over the first 20 plies (Tomašev et al. 2020; KataGo), or opening books with reversed-colour pairs (fishtest) |
| Anchors | None | MCTS or random baselines (OpenSpiel), BayesElo |
| Hyperparameter study | One factor at a time, one seed | Same design in Wang et al. 2019 on 6x6 Othello; multi-seed reporting per Agarwal et al. 2021 |

**Novelty:** the method reproduces known techniques. The literature check found the
"deterministic MCTS makes arena games non-independent" point only as asides in papers and
engineering docs, with no formal treatment. It also found no paper measuring value-head
calibration against playing strength. Both are absences after a few targeted searches, not proof.

Caveat on the draw result: it was verified from abstracts only, and it was not possible to
confirm whether those papers use "exactly five" or "five or more"; the repo uses five or more.

**Key references:**

- Silver et al. 2017, AlphaZero: https://arxiv.org/abs/1712.01815
- Wu 2019, KataGo: https://arxiv.org/abs/1902.10565
- Danihelka et al. 2022, Gumbel AlphaZero: https://iclr.cc/virtual/2022/poster/6418
- Rosin 2011, PUCB: https://doi.org/10.1007/s10472-011-9258-6
- Wang, Preuss, Plaat 2020, warm-start: https://arxiv.org/abs/2004.12357
- Wang et al. 2019, hyperparameter sweep: https://arxiv.org/abs/1903.08129
- Hsu et al. 2018, (8,8,5) solved: https://doi.org/10.3233/ICG-180061; 2020: https://doi.org/10.1016/j.tcs.2020.02.023
- Tomašev et al. 2020: https://arxiv.org/abs/2009.04374
- Neumann & Gros 2023: https://arxiv.org/abs/2210.00849
- Fishtest mathematics: https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html
- Czarnecki et al. 2020, non-transitivity: https://proceedings.neurips.cc/paper/2020/hash/ca172e964907a97d5ebd876bfdd4adbd-Abstract.html
- Agarwal et al. 2021: https://arxiv.org/abs/2108.13264
- Erion et al. 2021, expected gradients: https://doi.org/10.1038/s42256-021-00343-w
- SHAP `GradientExplainer` docs: https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html
- Sturmfels et al. 2020, baselines: https://doi.org/10.23915/distill.00022
- Koenen & Wright 2024, disagreement: https://arxiv.org/abs/2404.11330
- Adebayo et al. 2018, sanity checks: https://arxiv.org/abs/1810.03292
- McGrath et al. 2022: https://doi.org/10.1073/pnas.2206625119

## 6. Recommendations

1. **Fix the sign and lock it with tests.** Add win-in-one, block-in-one and "beats random"
   tests that fail on the current code.
2. **Add fixed anchors to every arena:** a random player, a one-ply tactical bot, and a rollout
   MCTS. This would have caught the bug on day one.
3. **Bring self-play back to the reference algorithm** (findings 2-4) before studying deviations
   from it.
4. **Replace arena noise with an opening book.** Enumerate distinct 2-3 ply openings, play each
   with colours reversed, and bootstrap over openings. The `--opening_set` path already exists in
   `scripts/arena.py`.
5. **Mark every pre-fix result as superseded** in `docs/README.md` and the top-level README, in
   the same style used for the arena confound.

## 7. Roadmap

| Horizon | Task | Acceptance criterion |
|---|---|---|
| Immediate | Sign fix and tactical tests | Fixed MCTS with uniform priors beats random at least 19 of 20; win-in-one gets the majority of visits |
| Immediate | Policy targets, per-move noise, draws admitted, sampler removed or re-keyed, remap deleted | No target is one-hot unless visits are; buffer contains z = 0; sampler label match is 100% |
| Immediate | Arena epsilon and score reporting | Logged epsilon equals applied epsilon; draws count as half |
| Short term | Batched leaf evaluation, cheaper move generation | At least 10x self-play games per hour on the 2080 Ti |
| Short term | Opening-book arena with anchors | Over 90% distinct trajectories; a fresh cycle beats the one-ply bot |
| Short term | Regenerate Cycles 1-2, back up artifacts | Cycle N beats Cycle N-1 with a bootstrap interval over openings that excludes 50% |
| Medium term | Game-level hold-out; 3-5 seeds per condition | Every reported comparison has seed-level spread |
| Medium term | Redo the tau and noise study as a round robin with ratings | Rating intervals separate, or the null result is reported as such |
| Long term | See section 8 | |

## 8. Research prospects

- **Evaluation independence.** Quantify effective sample size of arena matches as a function of
  simulations, noise and opening diversity, and compare Wilson, dedupe and opening-clustered
  intervals. Small, but the gap in the literature looks real, and the data-collection tooling
  already exists.
- **Calibration against ground truth.** Small m,n,k games are solvable exactly. Measuring
  value-head calibration and policy regret against a solver, alongside playing strength, would
  address the question the project already cares about with a reference that does not depend on
  self-play.
- **Attribution with controls.** Match baselines across methods, attribute the pre-tanh value,
  and add model-randomisation checks before interpreting differences between checkpoints.
- **Thesis framing.** "What it takes to trust a small-compute AlphaZero result" is a defensible
  topic, and this bug is its strongest case study.

## 9. Open questions

- Does Cycle 2 still beat Cycle 1 once both are regenerated with the fix? Unknown, and nothing in
  hand predicts it.
- Was the convention ever consistent in older evaluators? Selection and backup have had the
  current form since the first commit; the evaluator's history was not traced.
- What is on the server beyond what is in the docs? Buffers and checkpoints were not inspected.
- Does the (8,8,5) draw proof apply to the repo's five-or-more win rule? Probably, but unverified.
