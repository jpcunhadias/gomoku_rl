# Training length, buffer size and a second cycle: first local runs (2026-11-21)

**Status**: four small local runs at 100 simulations per move, one seed each. In short:

- The pipeline runs cleanly through two cycles, the network clearly adds to search, and the
  second cycle beat the tactical anchor where the first did not.
- The value head is the weak part. Its signal on held-out games is weak and unstable in the
  first cycle and not above a colour-only baseline in the second.
- That is not a matter of training length or of the head's design: given an exact tactical
  label, three head designs all learn it slowly. It looks like a matter of scale.

## Why this exists

Training used to run a fixed number of steps whatever the buffer held. A 40-game smoke buffer
was trained for about 39 passes: training value loss fell to 0.03 while held-out value loss
stayed at 0.21, and that held-out number was itself optimistic (split by position, not by game).
The trainer now sizes training in passes, holds out whole games, and reports held-out loss
every half pass; `scripts/calibrate_training_length.py` (`make calibrate CYCLE=N`) runs that
for a long time with early stopping off and plays the anchors along the way.

## The run

- Buffer: 120 self-play games from a fresh network, reference config but 100 simulations per
  move (not 400), 3,541 positions. Games ran 12 to 64 plies, median 29; 59 wins for Black, 60
  for White, 1 draw.
- Split by game: 96 games (2,855 positions) for training, 24 games (686 positions) held out.
- Fresh network, 12.9 passes, batch 128, anchors at 15 paired openings and 100 simulations.
- One seed. Everything ran on a laptop CPU.

| Passes | Train-data value loss | Held-out value loss | Held-out policy loss | vs search | vs tactical |
|---|---|---|---|---|---|
| 0.5 | 0.49 | 0.50 | 0.53 | | |
| 1.1 | 0.48 | 0.50 | 0.53 | 0.47 [0.25, 0.70] | 0.12 [0.03, 0.36] |
| 2.2 | 0.45 | 0.49 | 0.51 | 0.58 [0.34, 0.79] | 0.33 [0.15, 0.58] |
| 3.8 | 0.40 | 0.49 | 0.49 | | |
| 4.3 | 0.40 | 0.53 | 0.49 | 0.40 [0.20, 0.64] | 0.23 [0.09, 0.49] |
| 7.0 | 0.32 | 0.52 | 0.46 | | |
| 8.1 | 0.31 | 0.52 | 0.44 | 0.50 [0.27, 0.73] | 0.07 [0.01, 0.30] |
| 10.2 | 0.27 | 0.63 | 0.42 | | |
| 12.4 | 0.25 | 0.55 | 0.40 | 0.57 [0.33, 0.78] | 0.22 [0.08, 0.47] |
| 12.9 | 0.23 | 0.53 | 0.40 | | |

A value loss of 0.5 is what always predicting zero scores.

Value head of the final model, by how far a position is from the end of its game:

| Games | Position | Loss | Mean \|v\| | Sign right |
|---|---|---|---|---|
| Training | last 2 plies | 0.15 | 0.82 | 89% |
| Training | 13+ plies from the end | 0.26 | 0.57 | 75% |
| Held-out | last 2 plies | 0.64 | 0.65 | 52% |
| Held-out | 13+ plies from the end | 0.48 | 0.43 | 57% |

## What it shows

1. **The value head learned nothing that transfers.** Held-out value loss never went below
   the predict-zero level at any pass count, while the same loss on training data halved. On
   held-out games the final model picks the winner about half the time even two plies from the
   end, and does so confidently (mean |v| 0.65). This is memorisation, and no choice of
   training length fixes it: 96 games of cold-start play do not contain enough for the value
   head to learn from.
2. **The policy head does generalise.** Held-out policy loss fell steadily from 0.53 to 0.40
   and was still falling at 12.9 passes. With a random board symmetry on every draw, policy
   overfitting was not the limit here.
3. **Playing strength did not move.** Against search-only the score sat around 0.5 at every
   pass count, and against the tactical bot around 0.2, with wide intervals (15 openings).
   Nothing separates 1 pass from 13.

So the two heads want different things from the same data, and at this size the anchors
cannot tell the difference. The binding constraint is the number of games, not the number of
passes.

## What it does not show

- Anything about 400-simulation self-play, a 200+ game buffer, or a second cycle that starts
  from trained weights. Those are the server's job.
- Whether the default stopping rule is well tuned. On this curve it would have stopped at
  5.4 passes and kept the weights from 3.8, tripped by a single loss spike near 4.8 passes that
  appeared on training and held-out data alike. With 24 held-out games the curve is noisy;
  the defaults were left alone rather than tuned to one run.

## Second run: learning curve over buffer size

`scripts/learning_curve.py`. 500 fresh-network self-play games (100 simulations per move,
14,884 positions; 268 wins for Black, 229 for White, 3 draws). A fixed 100 games (3,001
positions) were held out, and a fresh model was trained for 8 passes on 100, 200 and 400 of the
others. Every row is scored on the same 100 held-out games; the interval on "winner picked"
comes from resampling those games. Anchors: 20 paired openings, 100 simulations. One seed.

| Training games | Held-out value loss | Winner picked, held-out [95%] | Winner picked, training | Held-out policy loss | vs search | vs tactical |
|---|---|---|---|---|---|---|
| 100 | 0.57 | 51% [45, 56] | 76% | 0.46 | 0.85 [0.64, 0.95] | 0.25 [0.11, 0.47] |
| 200 | 0.54 | 52% [46, 58] | 69% | 0.37 | 0.79 [0.57, 0.91] | 0.28 [0.13, 0.49] |
| 400 | 0.50 | 53% [48, 58] | 63% | 0.30 | 0.82 [0.61, 0.93] | 0.44 [0.25, 0.65] |

Each row is the checkpoint with the lowest held-out loss (7 to 8 passes). At no pass count, for
any size, did held-out value loss go meaningfully below 0.5.

The 400-game model's value head on held-out games, by distance from the end of the game:

| Position | Winner picked | Note |
|---|---|---|
| Last ply | 64% | the side to move has a win-in-one on the board in every one of these |
| Second-last ply | 56% | |
| 3-6 plies from the end | 51% | |
| 7-12 plies from the end | 46% | |
| 13+ plies from the end | 44% | |

### What the second run adds

1. **Four times the games did not make the value head generalise.** Winner picked on held-out
   games stays at 51-53% from 100 to 400 games, every interval containing 50%. More data did
   make it memorise less (76% down to 63% on training games), which is the healthy direction,
   but there is no sign of a threshold being approached.
2. **The reason is the data, not the amount of it.** In games between untrained players the
   result is close to a coin flip until someone stumbles into a win, so only the last ply or
   two carry any signal - and that is the only place the 400-game model does better than
   chance (64% on the last ply). A value head cannot learn from positions whose outcome is
   not determined by anything on the board.
3. **The policy head keeps improving with data**: held-out policy loss 0.46, 0.37, 0.30.
4. **The network does add something to search.** All three models scored about 0.8 against
   search-only at the same budget, with intervals above 0.5. Against the tactical bot the score
   rose with data (0.25, 0.28, 0.44) but the 400-game model is still not separated from it.

**Later correction.** Items 1 and 2 overstate it. A model trained through the normal pipeline
on 450 of these games (third run, below) picked the winner on about 60% of its own held-out
games, clearly above chance. So first-cycle data does carry some value signal; it is weak, and
whether a given model shows it varies from run to run and from one half-pass to the next.

### A caution about the anchor numbers

The first run's model (96 games, about 8 passes) scored 0.50 against search-only; this run's
100-game model at about 8 passes scored 0.85. The reported intervals cover which openings were
drawn, not which model came out of training, and the difference between two training runs on
similar data is evidently large. A single model's anchor score should not be read as the score
of its configuration until it has been repeated over seeds.

## Third run: a second cycle

Run through the normal pipeline (`cli/train/train_loop_main.py`, `cli/self_play/self_play_main.py`)
with the reference config, 100 simulations per move.

1. **Cycle 1 model**: trained on the 500-game buffer above (450 games for training, 50 held
   out). Early stopping kept the weights from 5.6 passes.
2. **Cycle 2 self-play**: 300 games with that model. They are shorter (22 plies on average,
   against 30) and Black wins more often (56% against 54%).
3. **Cycle 2 model**: trained from the cycle 1 weights on the cycle 2 buffer (the 300 new games
   plus the 7,500 positions the pipeline seeds from cycle 1). Held-out loss was best after one
   pass and training stopped at 2.5.

### Strength

| Match | Score | Verdict |
|---|---|---|
| Cycle 1 vs search-only (20 openings) | 0.90 [0.70, 0.97] | cycle 1 stronger |
| Cycle 2 vs search-only (20 openings) | 0.98 [0.80, 1.00] | cycle 2 stronger |
| Cycle 1 vs tactical (20 openings) | 0.51 [0.31, 0.71] | not separated |
| Cycle 2 vs tactical (20 openings) | 0.86 [0.65, 0.95] | cycle 2 stronger |
| Cycle 2 vs cycle 1 (30 openings) | 0.52 [0.35, 0.68] | not separated |

The network adds to search in both cycles. Cycle 2 beat the tactical bot where cycle 1 did
not, which is the first sign of a cycle improving the model - but the two are not separated
head to head, cycle 2's training was a single pass, and single models have already been seen
to vary widely. One seed is not enough to call this.

### Value head

On cycle 1's own held-out games (50 games, colour-only baseline 51%), the cycle 1 pipeline
model picked the winner on **60% [54, 67]**: 84% on the last ply, 59% on the second-last, 57-65%
earlier. During training the figure moved between 52% and 65% from one half-pass to the next on
the same held-out games.

On cycle 2 games (`scripts/learning_curve.py --cycle`, 100 games held out, fresh models):

| Model | Winner picked, held-out | Last ply | Second-last ply | Held-out policy loss |
|---|---|---|---|---|
| Fresh, 100 cycle 2 games | 52% [47, 56] | | | 1.24 |
| Fresh, 200 cycle 2 games | 54% [50, 58] | 94% | 15% | 1.16 |
| Cycle 1 model, not trained on these | 53% [48, 58] | 34% | 75% | 1.27 |

Black won 60% of these held-out games, so **always backing Black scores 60%**. None of the three
beats that. The last-ply and second-last-ply columns show why: each model gives one answer for
"the game is about to end" (the fresh model says the side to move wins, the cycle 1 model says
it loses) without telling whose threat it is. The hypothesis that value signal would appear
once self-play was between trained players is **not confirmed** at this size.

## Fourth run: is it the value head's design?

`debug/review_probes/value_head_probe.py`. Game outcomes are a noisy label, so this replaces
them with one that is a pure function of the board: +1 if the side to move can complete five
at once, -1 if only the opponent threatens to, 0 otherwise. All 800 games (17,279 training
positions, of which 718 are +1 and 804 are -1; 4,225 held out by game), value output only,
15 passes. Share of each class predicted correctly on held-out positions:

| Head | Pass 6 (+1 / -1) | Pass 9 | Pass 12 | Pass 15 |
|---|---|---|---|---|
| Current (one linear layer, small init) | 0.25 / 0.01 | 0.57 / 0.04 | 0.63 / 0.22 | 0.35 / 0.34 |
| Current, ordinary init | 0.00 / 0.01 | 0.01 / 0.00 | 0.04 / 0.00 | 0.11 / 0.00 |
| Standard AlphaZero head (hidden layer) | 0.01 / 0.00 | 0.32 / 0.23 | 0.34 / 0.34 | 0.58 / 0.38 |

Accuracy on training positions was about the same as on held-out ones throughout.

- **Every variant fails to fit, not to generalise.** For the first five or so passes each one
  predicts "neither" for everything, on training data too. After 15 passes (about 2,000 steps)
  none recognises more than about half of either class.
- **The head's design is not what limits it.** The standard head is steadier but not faster;
  ordinary initialisation is worse. Swapping the head would not have changed the results above.
- **The pipeline trains for at most six passes**, by which point none of the three has learned
  the simplest tactical fact the board contains.

Caveat: the label is 91% zeros, which by itself slows learning of the rare classes, so this is
a lower bound on how fast the network can learn tactics, not a measurement of it.

## Reading the runs together

- The pipeline is sound end to end and strength comes, so far, through the policy head: search
  guided by the learned prior beats search alone by a wide margin.
- The value head contributes little at this scale. It needs many more positions and steps to
  learn even one-ply tactics than a few hundred games and six passes provide, whatever its
  design. This is a property of the scale the project runs at, not a bug found in the code.
- "Winner picked on held-out games" is only meaningful next to the colour-only baseline;
  `scripts/learning_curve.py` now prints both.
- Training showed instability worth a look: held-out value accuracy swinging by ten points
  between half-passes, an occasional loss spike, and the probe's current head dropping from
  0.63 to 0.35 between passes 12 and 15. The learning rate (1e-3, no schedule) is the first
  thing to try lowering. Not tested.

## What this means for the server run

Nothing here blocks it. It does set expectations and suggest what to measure:

- Run several cycles and track, per cycle: the anchor scores, and winner-picked against the
  colour-only baseline on held-out games of that cycle.
- Repeat over seeds before reading any single comparison.
- If the value head should matter sooner, the options are more games per cycle, a lower
  learning rate, or giving the network tactical help (input planes marking squares that
  complete a five, or an auxiliary target). Each is a change to study on purpose, not a fix.
