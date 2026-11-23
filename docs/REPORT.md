# Explaining a self-play Gomoku agent, and checking the explanations

João Pedro Dias, November 2026.

This project builds an AlphaZero-style agent for 8×8 Gomoku, a page that shows how it chooses
its moves, and a way to check whether heatmap explanations of its network are true. Details
are in the documents linked from each section.

## Summary

- The agent was audited, corrected and retrained from scratch: three runs of eight cycles,
  400 self-play games per cycle. Each cycle beats or matches the one before it, and all 24
  checkpoints are rated on one scale.
- The demo page shows what each move is made of (the network's first guess, where the search
  went, the expected line, the value) next to facts that follow from the rules alone.
- A solver for wins forced by a chain of fours supplies those facts and an answer key: in a
  forced position, the stones the threat is built from.
- Scored against that key on 600 positions, five attribution methods agree with the rules far
  better than chance or a trivial baseline on the trained network (AUROC 0.91–0.95, against
  0.50 and 0.78), and all pass the random-weights check.
- On a network after one training cycle the same methods agree with the rules less than the
  trivial baseline, while still describing that network correctly. Agreement with the rules
  measures the method and the network together, and a map that looks sensible proves little.

## 1. The question

How can a game-playing agent's judgement be explained to a person in a way that is actually
true? Attribution heatmaps are the usual answer, and they are usually judged by how plausible
they look, because real tasks rarely come with a known right explanation.

This project's own first attribution pass shows why that is not enough: it produced
convincing heatmaps for an agent whose search, as it turned out, was choosing the opponent's
best moves. Nothing in the heatmaps showed it. In Gomoku a forced win or block can be computed
exactly, so for a large share of real positions the right answer is known.

## 2. The agent

A residual network (5 blocks, 64 channels) with a policy and a value head guides a PUCT tree
search. Training runs in cycles: 400 self-play games at 400 simulations per move, then training
on them with a hold-out by game and early stopping ([agent.md](agent.md)).

An audit of the original pipeline ([history/audit-2026-11.md](history/audit-2026-11.md))
found that the search maximised the child's value from the wrong side, so each player steered
towards the opponent's best moves: in stored games a win in one move was available 98 times
and played 6 times. Five more defects were fixed with it: one-hot policy targets, root noise
at the first move only, drawn games discarded, sampler labels detached from their samples, and
an arena that applied a different noise level from the one it recorded. Nothing measured
before the fix is used.

Matches start from generated openings, each played once per colour, and are scored with draws
as half and an interval over opening pairs.

- Each cycle beat the one before it in 18 of 21 comparisons and was never weaker; cycle 8 beat
  cycle 1 100–0 in every run.
- A round robin of all cycles (159 matches, 13,320 games) puts every checkpoint on one scale,
  with random play at 0, search without a network at 89 and a one-move tactical bot at 246.
  The final models rate 1496, 1784 and 1737.
- The value head orders same-colour positions correctly about three times in four from the
  fourth cycle on (0.75–0.79 at cycle 8, against 0.50 for chance) and is overconfident.

## 3. Showing what a move is made of

![The demo page: the network's first guess misses a win that the search finds](img/demo.png)

`make demo` opens a local page ([demo.md](demo.md)). It shows only quantities the move is
computed from: the network's policy (blue), the share of simulations through each move
(orange) with a replay of the search, the most-searched line, the busiest part of the search
tree, the value over the whole game, and the same position searched by cycles 1, 4 and 8. A
test checks that the page's visit counts equal the match player's.

Next to these it states what the rules settle: a win now, a forced block, a forced win with
its line spelled out, or the opponent's forced win and the moves that stop it. In the position
above the network puts 2% on the winning square; 400 simulations find it, 100 do not, and the
cycle-1 model does not.

## 4. An answer key from the rules

`game/threats.py` finds wins forced by a chain of fours, in which each attacking move leaves
the defender exactly one reply. Every reported line is replayed in the tests as a proof, and
on small boards the solver matches a search over all moves for every win within two moves. It
does not see threats built with open threes. In the final model's games it settles about 4
positions in 10, against 2 in 10 for one-move wins and blocks. For each forced position it
returns the stones the forced play builds on; removing them removes the threat.

The solver also showed two things about the agent:

- Training moves the tactics from the search into the network. In forced positions the
  network's first guess is almost never right at cycle 1 and right about 4 times in 5 at
  cycle 8. Defence is learned last.
- On the same 150 positions where the opponent has a forced win coming, the final models stop
  it 84 (seed 1), 143 (seed 2) and 128 (seed 3) times, in the order of their ratings. Starting
  their own forced wins they are close (136, 149, 147). This is the clearest lead on why seed
  1 ended weakest.

## 5. Do the heatmaps tell the truth?

The quantity explained is the network's probability of choosing one of the right moves.
Credit goes to stones, and a stone counted as absent is removed from the board, which leaves an
ordinary position. Five methods (gradient × input, Integrated Gradients, expected gradients via
SHAP, removing one stone at a time, Shapley values with stones as players) and two baselines
that ignore the network (a random ranking, and stones ranked by distance to the move) were
scored on 600 positions with four networks: seed 2 at cycles 1, 4 and 8, and random weights.
Each method was first tested on small networks whose true dependence is known. The metrics
follow the six families of the Quantus toolkit; full details in [attribution.md](attribution.md).

![Agreement with the rules by training stage](img/attribution_by_stage.png)

| Method | Random weights | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| Gradient × input | 0.50 | 0.56 | 0.87 | 0.92 |
| Integrated Gradients | 0.49 | 0.61 | 0.87 | 0.91 |
| Expected gradients | 0.50 | 0.64 | 0.90 | 0.95 |
| Occlusion | 0.49 | 0.66 | 0.90 | 0.94 |
| Shapley values | 0.49 | 0.63 | 0.89 | 0.95 |
| Nearest stones | 0.78 | 0.78 | 0.78 | 0.78 |

AUROC is the chance that a stone of the threat outranks another stone; intervals are ±0.01–0.02.

On the trained network every method beats both baselines, by 0.13–0.17 over the distance
ranking on the same positions, and the top-ranked stone is part of the threat in 90–95% of
positions. On random weights every method falls to chance and its maps are unrelated to the
trained network's, so the maps reflect what the network learned.

At cycle 1 every method falls below the distance ranking. The maps are still faithful:
removing stones in a method's order lowers that network's preference four to five times faster
than removing the threat stones. The cycle-1 network does not yet look at the threat, and the
maps say so. Agreement with the rules is therefore a joint property of method and network, and
a map that merely looks right is weak evidence, since ranking stones by distance alone
reaches 0.78.

On the trained network each method's ordering also lowers the network's preference faster than
the answer key's, so the network uses more than the key, plausibly the stones that close a
line's far end. Expected gradients, the method of the project's first attribution pass, is
among the best two. Shapley values are the best overall: tied first on agreement, first on
faithfulness at every stage, and the most stable when the board is rotated. The demo shows
them by default, with the measured score beside the map.

![The "why" section of the page](img/demo_why.png)

## 6. Limits

- One training configuration. The attribution study uses one run and positions from one
  model's games.
- The answer key covers threats built from fours; positions with nothing forced (about 6 in
  10) have no key and were not scored.
- Deletion favours removal-based methods somewhat; remove-and-retrain was not run.
- The network is not exactly symmetric (log P(right) moves by 0.38 when the board is turned),
  which limits the symmetry check.
- The agent's absolute strength is unknown: it is measured against its own earlier versions
  and weak fixed opponents.

## 7. What carries over to chess

The approach needs three parts: a model, an explanation method, and a rule engine that can say
which explanations are true. In chess the rule engine is python-chess with Stockfish, the model
Lc0 or Maia, and the claims an explanation makes (a hanging piece, a fork, a forced line) can be
checked the same way. Two practices carry over directly: compare against a trivial baseline,
and score explanations on a trained and a weak model, because agreement with the rules depends
on both.

## Code

| Part | Where |
|---|---|
| Training and evaluation | `train/`, `mcts/`, `scripts/arena.py`; [agent.md](agent.md) |
| The page | `demo/`, `make demo`; [demo.md](demo.md) |
| The solver | `game/threats.py`, `tests/test_threats.py` |
| Attribution methods and metrics | `explain/`, `scripts/evaluate_attributions.py`; [attribution.md](attribution.md) |
| Figure | `scripts/plot_attribution_stages.py` |

## References

- Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018.
- Arras, Osman and Samek, CLEVR-XAI: A benchmark dataset for the ground truth evaluation of
  neural network explanations, Information Fusion 81, 2022.
- Erion, Janizek, Sturmfels, Lundberg and Lee, Improving performance of deep learning models
  with axiomatic attribution priors and expected gradients, Nature Machine Intelligence 3,
  2021.
- Hedström et al., Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural
  Network Explanations and Beyond, JMLR 24, 2023.
- Hooker, Erhan, Kindermans and Kim, A Benchmark for Interpretability Methods in Deep Neural
  Networks, NeurIPS 2019.
- Petsiuk, Das and Saenko, RISE: Randomized Input Sampling for Explanation of Black-box
  Models, BMVC 2018.
- Samek, Binder, Montavon, Lapuschkin and Müller, Evaluating the visualization of what a deep
  neural network has learned, IEEE TNNLS 28(11), 2017.
- Silver et al., A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play, Science 362, 2018.
- Sundararajan, Taly and Yan, Axiomatic Attribution for Deep Networks, ICML 2017.
- Yeh et al., On the (In)fidelity and Sensitivity of Explanations, NeurIPS 2019.
- Zhang, Lin, Brandt, Shen and Sclaroff, Top-down Neural Attention by Excitation Backprop,
  ECCV 2016.
