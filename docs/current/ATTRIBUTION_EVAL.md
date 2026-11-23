# Do attribution heatmaps tell the truth about this network?

Step 2 of the demo's next steps (`EXPLAIN_DEMO.md`), started 2026-11-23.

## The question

An attribution method draws a heatmap of which stones made the network want a move. The
project's first attempt (`archive/XAI_LAYER.md`) produced convincing heatmaps for an agent
whose search was playing to lose, and had no way to notice. Here every method is scored
before anything is shown, in positions where the right answer is known.

In forced positions the solver (`game/threats.py`) says which moves are right and which
stones the threat is built from. That gives an answer key, which real-world benchmarks rarely
have (CLEVR-XAI built a synthetic dataset to get one).

## Setup

**What is explained.** f = log P(the network chooses one of the right moves), with the choice
restricted to the empty squares, exactly as the search receives it
(`explain/attribution.py`). Credit goes to stones; a stone that is "absent" is removed from
the board, which leaves a legal-looking Gomoku position, unlike masking pixels in an image.

**Positions.** 600 positions from the rating-match games of seed 2's cycle-8 model, 150 of
each kind: a one-move win, a forced block, a forced win with fours, an opponent's forced win
to stop. Each comes with its right moves and its answer key: the stones already on the board
that the forced play builds on (`Facts.evidence`).

**Networks.** Seed 2 at cycles 1, 4 and 8, and the same architecture with random weights.

**Methods** (`explain/attribution.py`), each tested on toy networks whose answer is known
(`tests/test_attribution.py`):

| Method | What it computes | Cost per position |
|---|---|---|
| Gradient x input | gradient of f times the input | one backward pass |
| Integrated Gradients (Sundararajan et al., 2017) | path integral from the board with every stone removed, 64 steps | ~50 ms |
| Expected gradients (Erion et al., 2021), via SHAP's GradientExplainer | the same, averaged over 32 real positions as references; the method of the first pass | ~0.2 s |
| Occlusion | f minus f with that one stone removed | one pass per stone |
| Shapley values | stones as players, 64 sampled orders (antithetic pairs) | 0.2-0.6 s |

**Baselines**, which know nothing about the network: a random score per stone, and "nearest"
(stones closer to a right move score higher).

**Metrics** (`explain/metrics.py`), in the six families the Quantus toolkit uses (Hedström et
al., JMLR 2023):

| Family | Measure here | Source of the idea |
|---|---|---|
| Localisation | AUROC of key stones against the rest; precision at k = |key|; pointing (is the top stone in the key); relevance mass (share of positive credit on the key) | pointing game (Zhang et al., ECCV 2016); relevance rank and mass accuracy (Arras, Osman and Samek, Information Fusion 2022) |
| Faithfulness | mean fall in f over the first 8 removals, in the method's order (deletion), and mean rise over the first 8 additions to the empty board (insertion) | region perturbation (Samek et al., IEEE TNNLS 2017); deletion and insertion (Petsiuk, Das and Saenko, BMVC 2018) |
| Randomisation | the same localisation scores on the random-weights network; rank correlation between the trained and the random network's maps of the same position | model-parameter randomisation test (Adebayo et al., NeurIPS 2018) |
| Robustness | rank correlation between a map and the map of the same position rotated or mirrored, turned back | sensitivity of explanations (Yeh et al., NeurIPS 2019); the board's symmetries make it concrete here |
| Complexity | Gini coefficient of the absolute credit | Quantus' sparseness |
| Axioms | Integrated Gradients sums to f(position) - f(empty board); Shapley values sum to it exactly | tested in `tests/test_attribution.py`, and the IG error reported per run |

Every mean comes with a 95% interval from resampling positions (2,000 resamples), and methods
are compared on the same positions (paired differences). The answer key is also used as an
ordering in the faithfulness test, to ask whether the network depends on the key stones.

Not run: remove-and-retrain (ROAR, Hooker et al., NeurIPS 2019), which needs a retraining per
method and removal level.

## What was expected, written down before the full run

A 12-position smoke test of the script had been seen when these were written.

1. On cycle 8, every method beats both baselines on agreement with the answer key.
2. On the random-weights network, agreement falls to the level of the random baseline, and its
   maps share nothing with cycle 8's.
3. Agreement grows from cycle 1 to cycle 8, as the network's first guess improves in forced
   positions (`EXPLAIN_DEMO.md`, the stage probe).
4. On faithfulness, occlusion and Shapley values look best. That is partly built in: the test
   removes stones, as they do. It is reported as a caveat, not as a win.

## Results

Run 2026-11-23, 600 positions, all numbers mean [95% interval over positions].

### Agreement with the answer key (AUROC: chance that a key stone outranks another stone)

| Method | Cycle 1 | Cycle 4 | Cycle 8 | Random weights |
|---|---|---|---|---|
| Gradient x input | 0.56 [0.54, 0.57] | 0.87 [0.86, 0.89] | 0.92 [0.91, 0.93] | 0.50 [0.48, 0.51] |
| Integrated Gradients | 0.61 [0.60, 0.63] | 0.87 [0.86, 0.89] | 0.91 [0.90, 0.93] | 0.49 [0.48, 0.51] |
| Expected gradients (SHAP) | 0.64 [0.62, 0.66] | 0.90 [0.88, 0.91] | **0.95 [0.94, 0.96]** | 0.50 [0.48, 0.51] |
| Occlusion | 0.66 [0.65, 0.68] | 0.90 [0.89, 0.91] | 0.94 [0.92, 0.95] | 0.49 [0.48, 0.51] |
| Shapley values | 0.63 [0.61, 0.64] | 0.89 [0.88, 0.90] | **0.95 [0.94, 0.96]** | 0.49 [0.48, 0.51] |
| *Baseline: random* | 0.50 | 0.50 | 0.50 | 0.50 |
| *Baseline: nearest stones* | 0.78 [0.77, 0.79] | 0.78 | 0.78 | 0.78 |

The other localisation measures tell the same story. At cycle 8 the top stone is a key stone
in 90-95% of positions (pointing; nearest 63%, chance 22%), and 81-88% of the top-|key| stones
are key stones (chance 24%). Paired on the same positions, every method beats "nearest" at
cycle 8 by 0.13 to 0.17 AUROC (all intervals above zero).

By kind of position, at cycle 8: one-move wins and blocks 0.94-0.99, forced wins 0.91-0.94,
**defence the hardest at 0.84-0.89** (expected gradients and Shapley values best).

### Faithfulness (mean fall in log P(right) over the first 8 removals)

| Ordering | Cycle 1 | Cycle 4 | Cycle 8 | Random weights |
|---|---|---|---|---|
| Gradient x input | 0.40 | 1.77 | 3.51 | 0.05 |
| Integrated Gradients | 0.42 | 1.81 | 3.58 | 0.05 |
| Expected gradients | 0.40 | 1.76 | 3.61 | 0.04 |
| Occlusion | 0.47 | 1.82 | 3.56 | 0.05 |
| Shapley values | **0.48** | **1.90** | **3.79** | 0.05 |
| The answer key first | 0.10 | 1.37 | 3.07 | 0.00 |
| Nearest stones first | 0.07 | 1.35 | 2.99 | 0.00 |
| Random order | 0.03 | 0.70 | 1.51 | 0.00 |

Intervals are about +-0.1 at cycle 8 (`summary.json`); insertion ranks the methods the same way.

### The other checks

- **Randomisation.** On the random-weights network every method falls to chance (AUROC
  0.49-0.50), and its maps share nothing with cycle 8's (rank correlation of |credit| between
  -0.01 and 0.00). All five pass the sanity check of Adebayo et al.
- **Symmetry.** Turning the board and turning the map back gives a rank correlation of
  0.72-0.81 with the original map (Shapley values most stable). Part of that gap is the
  network's own: it is not exactly symmetric, and log P(right) changes by 0.38 on average when
  the board is turned, although it was trained on all eight symmetries.
- **Sparsity** (Gini of |credit| at cycle 8): occlusion 0.61, the others 0.45-0.51.
- **Completeness.** Integrated Gradients' sum misses f(position) - f(empty) by a median 0.5%
  at cycle 8 (2% at cycle 1).
- **First guess right or wrong.** At cycle 8 the maps agree with the key about as well when the
  network's first guess is wrong (130 positions) as when it is right (470): 0.90-0.93 against
  0.91-0.96. The network sees the threat even when it prefers another move.

### Against what was expected

1. **Every method beats both baselines on cycle 8: yes**, by a clear margin.
2. **Random weights fall to chance and share nothing with cycle 8: yes**, for all five.
3. **Agreement grows with training: yes**, from 0.56-0.66 to 0.87-0.90 to 0.91-0.95. Not
   expected: **at cycle 1 every method agrees with the rules less than the "nearest stones"
   baseline** (0.12 to 0.22 lower, paired).
4. **Removal-based methods best on faithfulness: half right.** Shapley values are best at every
   stage; occlusion is not ahead of the gradient methods.

### What it means

- **The heatmaps are faithful to the network, and the network becomes rule-like with
  training.** At cycle 1 the methods' orderings still remove f four to five times faster than
  the answer key's (0.40-0.48 against 0.10): they correctly find what that network depends on,
  which is not yet the threat. Agreeing with the rules is a property of method *and* network;
  low agreement on a weak network is not evidence that a method is broken.
- **A plausible-looking map is not enough.** The trivial "nearest stones" ranking agrees with
  the rules 78% of the time without looking at the network at all. Any heatmap of an untrained
  or weak network that "looks right" should be held against that number.
- **The network depends on more than the key.** At cycle 8 every method's ordering removes f
  faster than the answer key does (3.5-3.8 against 3.1). The key is the stones the threat is
  built from; the network also uses others, plausibly those that close a line's far end, which
  the rules also care about but the key leaves out by design.
- **The first pass's methods hold up on the trained network.** Expected gradients is among the
  best two; Integrated Gradients is the weakest on agreement (0.91), most visibly on one-move
  wins, while being as faithful as the others.
- **Which method for the page.** Shapley values: top on agreement (tied with expected
  gradients), best on faithfulness at every stage, most stable under symmetry, and about
  0.3 s per position. Gradient x input is nearly as good on agreement at 1% of the cost.

### Limits

- One seed, one run of training; positions from one model's games.
- The answer key covers threats built from fours. Defence is the weakest kind partly because
  several stopping moves with different reasons are pooled into one target.
- Relevance mass is not meaningful for "nearest" (its scores are all negative), so it is left
  out of that comparison.
- Expected gradients compares against 32 real positions; another background could rank it
  differently.

## On the page

The demo's "Why the network wants the right move" section shows one method's map for the
right moves, Shapley values by default, with the answer-key stones ringed and the method's
measured agreement with the rules for the selected checkpoint written beside it (or a note
that the checkpoint was not measured). The numbers come from `demo/attribution_scores.json`,
written by `summarise --demo-out`. It appears only where the rules name a right move, which is
where the methods were tested.

## How to reproduce

```bash
for n in s2c8 s2c4 s2c1 random; do
  uv run python scripts/evaluate_attributions.py run checkpoints/server_baseline_2026-11-21 --network $n &
done; wait
uv run python scripts/evaluate_attributions.py summarise --demo-out demo/attribution_scores.json
```

Needs the baseline run's match results and checkpoints (`checkpoints/server_baseline_2026-11-21`,
not in the repository). About 20 minutes on the Mac with the four networks in parallel.
Output in `checkpoints/attribution_eval/` (records per network, maps, `summary.json`).
