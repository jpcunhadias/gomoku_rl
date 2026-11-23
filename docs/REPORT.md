# Explaining a self-play Gomoku agent, and checking the explanations

João Pedro Dias, November 2026. A short report of the whole project; the detailed write-ups it
draws on are linked in each section.

## Summary

- An AlphaZero-style agent for 8×8 Gomoku (five in a row) was audited, corrected and retrained
  from scratch: three seeds, eight cycles of 400 self-play games each. Each cycle beats the one
  before it or is level with it, never weaker, and all 24 checkpoints sit on one rating scale.
- A demo page shows what each move is made of: the network's first guess, where the search
  went, the line it expects and the value it gives, next to facts that follow from the rules
  alone.
- A solver for wins forced by a chain of fours supplies those facts, and with them an
  **answer key**: in a forced position, the stones the threat is built from are known.
- Five attribution methods (heatmaps of "which stones made the network want this move") were
  scored against that answer key on 600 positions and four networks. On the trained network
  all five agree with the rules far better than chance or a trivial baseline (AUROC 0.91–0.95
  against 0.50 and 0.78), and all five pass the random-weights sanity check.
- **The same methods, applied to a network after one training cycle, agree with the rules less
  than the trivial baseline does, while still being faithful to that network.** Agreement with
  the rules measures the method and the network together, and a heatmap that merely looks
  sensible proves little.

## 1. The question

How do you explain a game-playing agent's judgement to a person, in a way that is actually
true? Attribution heatmaps are the usual answer, and they are usually judged by how plausible
they look, because real tasks rarely have a known right explanation to compare against.

This project's own first attempt shows why that is not enough. Its earlier attribution pass
(`archive/XAI_LAYER.md`) produced convincing heatmaps for an agent whose search, it later
turned out, was choosing the opponent's best moves for itself. Nothing in the heatmaps showed
it.

Gomoku is small enough to do better: a forced win or a forced block can be computed exactly,
so the right answer is known for a large share of real positions.

## 2. The agent

**Setup.** A residual network (5 blocks, 64 channels; input: the mover's stones, the
opponent's stones, a constant plane) with a policy and a value head, guiding a PUCT Monte
Carlo tree search, trained by self-play in cycles: 400 games at 400 simulations per move, then
training on them with a game-level hold-out and early stopping.

**Audit** (`archive/PROJECT_REVIEW_2026-11-21.md`). The original pipeline maximised the
child's value from the wrong side, so the search steered towards the opponent's best moves: in
stored games a win in one move was available 98 times and played 6 times. Five more defects
were found and fixed: policy targets that were one-hot from ply 3, root noise only at the
first move, drawn games discarded, sampler labels that did not belong to their samples, and an
arena that applied a different noise level from the one it recorded. Every number recorded
before the audit was set aside.

**Baseline** (`current/BASELINE_RUN.md`). Matches are played from generated openings, each
once per colour, scored with draws as half, with an interval over opening pairs.

- Each cycle beat the one before it in 18 of 21 comparisons and was never weaker; cycle 8 beat
  cycle 1 by 100–0 in every seed.
- A round robin of all cycles (159 matches, 13,320 games) puts every model on one rating
  scale, with random play at 0, search without a network at 89 and a one-move tactical bot at
  246. The final models rate 1496, 1784 and 1737.
- The value head starts ordering same-colour positions correctly from about the fourth cycle
  (concordance 0.75–0.79 at cycle 8 against 0.50 for chance) and is overconfident.

## 3. Showing what a move is made of

![The demo page: the network's first guess misses a win that the search finds](img/demo.png)

`make demo` opens a local page (`current/EXPLAIN_DEMO.md`). It shows only quantities the move
is actually chosen from: the network's policy (blue), the share of simulations that went
through each move (orange) with a replay of the search, the most-searched line, the value
before and after search over the whole game, the busiest part of the search tree growing as
the search runs, and the same position searched by cycles 1, 4 and 8. A test checks that the
page's visit counts are exactly the match player's.

Next to these it shows what the rules settle, from the solver below: a win now, a block, a
forced win with its line spelled out, or a forced win the opponent threatens and the moves
that stop it. In the position above the network puts 2% on the winning square; 400
simulations find it, 100 do not, and the cycle-1 model does not.

## 4. An answer key from the rules

`game/threats.py` finds wins forced by a **chain of fours**: each attacking move leaves its
player one move from five, so the defender has exactly one reply. It is exact: tests replay
every reported line as a proof, and on small boards it matches a search over all moves for
every win within two moves. A typical position takes 0.2 ms. It does not see threats built
with open threes, so "nothing forced" means nothing forced by fours.

In the final model's games it settles about 4 positions in 10, against 2 in 10 for one-move
facts. For each forced position it also returns the **answer key**: the stones already on the
board that the forced play builds on. Removing them removes the threat, which the tests check
with the board's own rules.

Two findings came from the solver alone:

- **Training moves the tactics from the search into the network.** In sampled forced
  positions the network's first guess is almost never right at cycle 1 and right about 4
  times in 5 at cycle 8; defence is learned last.
- **A lead on why seed 1 is the weakest.** On the same 150 positions where the opponent has a
  forced win coming, the final models stop it in 84 (seed 1), 143 (seed 2) and 128 (seed 3)
  of 150, in the order of their ratings. Taking their own forced wins they are close (136,
  149, 147).

## 5. Do the heatmaps tell the truth?

Full write-up: `current/ATTRIBUTION_EVAL.md`.

**Setup.** The quantity explained is the network's probability of choosing one of the right
moves; credit goes to stones, and an absent stone is simply removed, which in Gomoku leaves a
legal-looking position rather than an artefact. Five methods: gradient × input, Integrated
Gradients, expected gradients (SHAP's GradientExplainer, the method of the first pass),
removing one stone at a time, and Shapley values with stones as players. Two baselines that
ignore the network: a random ranking, and stones ranked by distance to the move. Each method
was first tested on toy networks whose true dependence is known. 600 positions (150 each of
one-move wins, forced blocks, forced wins, threats to stop), four networks (seed 2 at cycles
1, 4, 8, and random weights). Metrics follow the six families of the Quantus toolkit;
intervals from resampling positions; methods compared on the same positions. The expectations
were written down before the full run.

![Agreement with the rules by training stage](img/attribution_by_stage.png)

| Method | Random weights | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| Gradient × input | 0.50 | 0.56 | 0.87 | 0.92 |
| Integrated Gradients | 0.49 | 0.61 | 0.87 | 0.91 |
| Expected gradients | 0.50 | 0.64 | 0.90 | **0.95** |
| One stone removed | 0.49 | 0.66 | 0.90 | 0.94 |
| Shapley values | 0.49 | 0.63 | 0.89 | **0.95** |
| *Nearest stones* | 0.78 | 0.78 | 0.78 | 0.78 |

AUROC: the chance that a stone of the threat outranks another stone. Intervals ±0.01–0.02.

**Findings**

1. **On the trained network every method beats both baselines** (by 0.13–0.17 over "nearest
   stones", paired). The pointing game agrees: the top stone is part of the threat in 90–95%
   of positions.
2. **Every method passes the model-randomisation check.** On random weights all fall to
   chance, and their maps share nothing with the trained network's (rank correlation ≈ 0).
3. **Agreement with the rules is a property of method and network together.** At cycle 1 every
   method is *below* the distance baseline, yet removing stones in the method's order lowers
   that network's preference four to five times faster than removing the threat stones: the
   heatmaps are faithful to a network that does not yet look at the threat.
4. **A plausible-looking map proves little.** Ranking stones by distance, without the network,
   reaches 0.78.
5. **The trained network depends on more than the answer key**: each method's ordering removes
   its preference faster than the key's does, plausibly through stones such as those closing a
   line's far end, which the key leaves out by design.
6. **The first pass's methods hold up on the trained network.** Expected gradients is among
   the best two; Integrated Gradients agrees least (0.91), while being as faithful as the
   others.
7. **Shapley values come out best overall**: tied best on agreement, most faithful at every
   stage, most stable when the board is rotated. Gradient × input comes close on agreement at
   1% of the cost.

The page now shows this directly: for every position where the rules name a right move, it
draws one method's map with the answer-key stones ringed, and writes the method's measured
agreement for that checkpoint beside it.

![The "why" section of the page](img/demo_why.png)

## 6. Limits

- One training configuration; the attribution study uses one seed and positions from one
  model's games.
- The answer key covers threats built from fours; positions with nothing forced (about 6 in 10)
  have no key, and the methods were not scored there.
- Faithfulness by removal favours removal-based methods somewhat, since the test removes
  stones as they do; remove-and-retrain (Hooker et al., 2019) was not run.
- The network is not exactly symmetric (its output changes by 0.38 in log-probability when the
  board is turned), which limits the symmetry check.
- The agent's absolute strength is unknown: everything is measured against its own earlier
  versions and weak fixed opponents.

## 7. What carries over to chess

The method does not depend on Gomoku: a model, an explanation method, and a rule engine that
can say which explanations are true. In chess the rule engine is python-chess with Stockfish,
the model Lc0 or Maia, and the claims explanations make (a hanging piece, a fork, a forced
line) can be checked the same way. Two lessons travel with it: compare against a trivial
baseline, and score explanations on the trained model and on a weak one, because agreement
with the rules depends on both.

## Where everything is

| What | Where |
|---|---|
| The page | `make demo`; `demo/`; `current/EXPLAIN_DEMO.md` |
| The solver | `game/threats.py`; `tests/test_threats.py` |
| Attribution methods and metrics | `explain/`; `tests/test_attribution*.py` |
| The evaluation | `scripts/evaluate_attributions.py`; `current/ATTRIBUTION_EVAL.md` |
| Training baseline and ratings | `current/BASELINE_RUN.md` |
| The audit | `archive/PROJECT_REVIEW_2026-11-21.md` |
| This report's figure | `scripts/plot_attribution_stages.py` |

## References

- Adebayo et al., "Sanity Checks for Saliency Maps", NeurIPS 2018.
- Arras, Osman and Samek, "CLEVR-XAI: A benchmark dataset for the ground truth evaluation of
  neural network explanations", Information Fusion 81, 2022.
- Erion, Janizek, Sturmfels, Lundberg and Lee, "Improving performance of deep learning models
  with axiomatic attribution priors and expected gradients", Nature Machine Intelligence 3,
  2021.
- Hedström et al., "Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural
  Network Explanations and Beyond", JMLR 24, 2023.
- Hooker, Erhan, Kindermans and Kim, "A Benchmark for Interpretability Methods in Deep Neural
  Networks", NeurIPS 2019.
- Petsiuk, Das and Saenko, "RISE: Randomized Input Sampling for Explanation of Black-box
  Models", BMVC 2018.
- Samek, Binder, Montavon, Lapuschkin and Müller, "Evaluating the visualization of what a deep
  neural network has learned", IEEE TNNLS 28(11), 2017.
- Sundararajan, Taly and Yan, "Axiomatic Attribution for Deep Networks", ICML 2017.
- Yeh et al., "On the (In)fidelity and Sensitivity of Explanations", NeurIPS 2019.
- Zhang, Lin, Brandt, Shen and Sclaroff, "Top-down Neural Attention by Excitation Backprop",
  ECCV 2016.
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play", Science 362, 2018.
