# Scoring attribution heatmaps against the rules

Attribution methods draw a heatmap of which stones made the network want a move. Such maps are
usually judged by how plausible they look, because real tasks rarely have a known right
answer. Here the forced-win solver provides one: in a forced position it names the right
moves and the stones the threat is built from. Every method is scored against that answer
key, and against the network itself, before the demo shows it.

## Setup

**Quantity explained.** f = log P(the network chooses one of the right moves), with the choice
restricted to the empty squares as the search receives it. Credit goes to stones. A stone
counted as absent is removed from the board, which leaves an ordinary position (unlike
masking pixels in an image).

**Positions.** 600 from the rating-match games of seed 2's final model, 150 of each kind: a
one-move win, a forced block, a forced win with fours, an opponent's forced win to stop.

**Networks.** Seed 2 at cycles 1, 4 and 8, and the same architecture with random weights.

**Methods** (`explain/attribution.py`). Each is tested on small hand-built networks whose
dependence on the stones is known (`tests/test_attribution.py`).

| Method | Computes | Time per position |
|---|---|---|
| Gradient × input | Gradient of f times the input | ~5 ms |
| Integrated Gradients | Path integral from the board with every stone removed, 64 steps | ~50 ms |
| Expected gradients (SHAP's GradientExplainer) | The same, averaged over 32 real positions as references | ~0.2 s |
| Occlusion | f minus f with that one stone removed | ~15 ms |
| Shapley values | Stones as players, 64 sampled orders in antithetic pairs | 0.2–0.6 s |

Baselines that ignore the network: a random score per stone, and "nearest", which ranks
stones by distance to the closest right move.

**Metrics** (`explain/metrics.py`), following the six families of the Quantus toolkit:

| Family | Measure |
|---|---|
| Localisation | AUROC of answer-key stones against the other stones; precision at k = key size; pointing (is the top stone in the key); share of positive credit on the key |
| Faithfulness | Mean fall in f over the first 8 removals in the method's order (deletion), and mean rise over the first 8 additions to the empty board (insertion) |
| Randomisation | Localisation on the random-weights network; rank correlation between the trained and random networks' maps of the same position |
| Robustness | Rank correlation between a map and the map of the rotated or mirrored position, turned back |
| Complexity | Gini coefficient of the absolute credit |
| Axioms | Integrated Gradients sums to f(position) − f(empty board); Shapley values sum to it exactly |

Means come with 95% intervals from resampling positions, and methods are compared on the same
positions. Four expectations were written down before the full run: every method beats both
baselines on cycle 8; on random weights every method falls to chance; agreement grows with
training; and the removal-based methods look best on faithfulness, partly because that test
removes stones as they do.

## Results

Agreement with the answer key (AUROC; chance is 0.50; intervals ±0.01–0.02):

| Method | Random weights | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| Gradient × input | 0.50 | 0.56 | 0.87 | 0.92 |
| Integrated Gradients | 0.49 | 0.61 | 0.87 | 0.91 |
| Expected gradients | 0.50 | 0.64 | 0.90 | 0.95 |
| Occlusion | 0.49 | 0.66 | 0.90 | 0.94 |
| Shapley values | 0.49 | 0.63 | 0.89 | 0.95 |
| Random baseline | 0.50 | 0.50 | 0.50 | 0.50 |
| Nearest baseline | 0.78 | 0.78 | 0.78 | 0.78 |

![Agreement with the rules by training stage](img/attribution_by_stage.png)

At cycle 8 the top-ranked stone is in the key in 90–95% of positions (nearest 63%, chance
22%). Paired on the same positions, every method beats "nearest" by 0.13–0.17. By kind of
position, one-move wins and blocks reach 0.94–0.99, forced wins 0.91–0.94, and threats to
stop 0.84–0.89, the hardest.

Faithfulness (mean fall in log P(right) over the first 8 removals; intervals about ±0.1 at
cycle 8; insertion ranks the methods the same way):

| Order of removal | Random weights | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| Gradient × input | 0.05 | 0.40 | 1.77 | 3.51 |
| Integrated Gradients | 0.05 | 0.42 | 1.81 | 3.58 |
| Expected gradients | 0.04 | 0.40 | 1.76 | 3.61 |
| Occlusion | 0.05 | 0.47 | 1.82 | 3.56 |
| Shapley values | 0.05 | 0.48 | 1.90 | 3.79 |
| Answer key first | 0.00 | 0.10 | 1.37 | 3.07 |
| Nearest first | 0.00 | 0.07 | 1.35 | 2.99 |
| Random order | 0.00 | 0.03 | 0.70 | 1.51 |

Other checks:

- Randomisation: on random weights all five methods sit at chance, and their maps are
  uncorrelated with the trained network's (rank correlation −0.01 to 0.00).
- Symmetry: a map and the map of the turned board agree with rank correlation 0.72–0.81
  (Shapley values highest). The network itself is not exactly symmetric: log P(right) moves by
  0.38 on average when the board is turned.
- Sparsity (Gini at cycle 8): occlusion 0.61, the others 0.45–0.51.
- Completeness: Integrated Gradients misses f(position) − f(empty) by a median 0.5% at cycle 8.
- When the network's first guess is wrong (130 of 600 positions at cycle 8), agreement with
  the key is about as high as when it is right: the network sees the threat but prefers
  another move.

Three of the four expectations held. The fourth half held: Shapley values are the most faithful
at every stage, occlusion is not ahead of the gradient methods.

## Interpretation

- On the trained network all five methods point at the threat, and they do so because of what
  the network learned: on random weights they point nowhere in particular.
- Agreement with the rules depends on the network as much as on the method. At cycle 1 every
  method agrees less than the distance baseline, yet removing stones in the method's order
  lowers that network's preference four to five times faster than removing the threat stones.
  The maps describe the cycle-1 network correctly; that network does not yet look at the
  threat.
- A sensible-looking map is weak evidence: ranking stones by distance, without the network,
  reaches 0.78.
- The trained network uses more than the answer key (each method's order removes its
  preference faster than the key's), plausibly stones such as those closing a line's far end,
  which the key leaves out by design.
- Expected gradients, used in the project's first attribution pass, is among the best two;
  Integrated Gradients agrees least, while being as faithful as the others.
- Shapley values are the best overall: tied first on agreement, first on faithfulness, most
  stable under symmetry. The demo uses them by default. Gradient × input is nearly as good on
  agreement at 1% of the cost.

## Limits

- One training run; positions from one model's games.
- The answer key covers threats built from fours. Positions with nothing forced (about 6 in 10)
  have no key and were not scored.
- Threats to stop pool several stopping moves into one target, which makes them harder.
- Deletion favours removal-based methods somewhat. Remove-and-retrain (Hooker et al., 2019) was
  not run.
- Expected gradients depends on its 32 reference positions.

## Reproducing

```bash
for n in s2c8 s2c4 s2c1 random; do
  uv run python scripts/evaluate_attributions.py run checkpoints/server_baseline_2026-11-21 --network $n &
done; wait
uv run python scripts/evaluate_attributions.py summarise --demo-out demo/attribution_scores.json
uv run python scripts/plot_attribution_stages.py
```

Needs the baseline run's match results and checkpoints (not tracked). About 20 minutes on a
laptop with the four networks in parallel. Output in `checkpoints/attribution_eval/`.

## References

- Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018.
- Arras, Osman and Samek, CLEVR-XAI, Information Fusion 81, 2022.
- Erion et al., Improving performance of deep learning models with axiomatic attribution
  priors and expected gradients, Nature Machine Intelligence 3, 2021.
- Hedström et al., Quantus, JMLR 24, 2023.
- Hooker et al., A Benchmark for Interpretability Methods in Deep Neural Networks, NeurIPS 2019.
- Petsiuk, Das and Saenko, RISE, BMVC 2018.
- Samek et al., Evaluating the visualization of what a deep neural network has learned, IEEE
  TNNLS 28(11), 2017.
- Sundararajan, Taly and Yan, Axiomatic Attribution for Deep Networks, ICML 2017.
- Yeh et al., On the (In)fidelity and Sensitivity of Explanations, NeurIPS 2019.
- Zhang et al., Top-down Neural Attention by Excitation Backprop, ECCV 2016.
