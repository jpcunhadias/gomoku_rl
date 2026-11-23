# The demo: how the agent picks a move

First version, 2026-11-23. This is the project's original aim: show, on a page someone can
use, what a search-plus-network agent bases a move on.

```bash
make demo        # opens http://localhost:8501
```

It runs from a fresh clone: three checkpoints are kept in `demo/weights/` (seed 2 at cycles 1,
4 and 8, weights only, 1.6 MB each). If a fuller set is on the machine it is used instead:
the page looks in `checkpoints/server_baseline_2026-11-21/models/`, then `checkpoints/models/`,
then `demo/weights/`, or only in the folder named by `GOMOKU_DEMO_MODELS`. With the three
shipped files the seed is fixed and the cycle slider has three stops; with all 24 every seed
and cycle can be chosen.

## The idea

The earlier attribution pass (`archive/XAI_LAYER.md`) produced plausible heatmaps for an agent
whose search was playing to lose. The lesson taken from that: an explanation has to be
something that cannot be wrong about the agent, and it has to be shown next to something that
is certainly true about the position.

So the page shows no attribution method at all. It shows:

1. **The numbers the move is chosen from.** The network's policy over the empty squares (the
   "first guess"), how many simulations of the search started with each move, the value the
   search gave each move, and the most-searched line. The agent plays the most-searched move,
   so these cannot disagree with what it does. `tests/test_demo.py` checks that the page's
   visit counts are exactly the match player's for the same evaluator and budget.
2. **Facts from the rules.** One-move wins and forced blocks, and, since the solver in
   `game/threats.py` (2026-11-23), wins forced by a chain of fours up to five moves and the
   moves that stop the opponent's. These use no model. Under the boards the page says what
   the rules settle and whether the agent's move agrees.

Whether the agent is *right* is then visible instead of assumed.

## What is on the page

| Part | What it shows | Where the number comes from |
|---|---|---|
| First guess (blue board) | Share of the network's policy on each empty square | One forward pass, masked to legal moves and renormalised, as the search sees it |
| After search (orange board) | Share of the simulations that started with each move | Root children's visit counts in `mcts/mcts.py` |
| Numbered stones | The expected line: most-searched move, most-searched reply, and so on | The same tree. It stops at six moves, or where a reply has fewer visits than 1/50 of the budget (at least 3) |
| The search tree | The busiest branches of the search, one column per move ahead: node size and line width by simulations, the expected line in orange, the moves that did not make the cut counted as "other moves". It grows with the replay. Hovering a branch draws it on the "After search" board; clicking a first move plays it; arrow keys move between branches | The same tree, read at every recorded step (`Analysis.tree`). Below the root, a node keeps at most 5, 3, 2, 2 children at successive depths, each with at least 2% of the budget |
| Search slider and "Replay the search" | The orange board after every 1/16 of the budget | Snapshots taken while the search ran; the replay shows them again, it is not a second search |
| Marked squares ("win", "block", "threat", "forced", "stops") and the sentence under the boards | What the rules settle: a one-move win, a forced block, a lost position, the moves that start a forced win with fours, the moves that stop the opponent's (marked when there are at most 8). The sentence spells out the forced line | `game.threats.position_facts`, the rules only; see "The solver" below |
| Squares it searched most | First guess, search share and the search's value per move | The value is `-child.Q`: a child's Q is kept for the player who moves next |
| Value estimate over the game | The network's value and the search's value of each position, turned so that up is good for Black | `Snapshot.net_value` and the root's Q |
| Why the network wants the right move | One attribution method's credit per stone for the right moves (violet supports, grey works against), the answer-key stones ringed, and the method's measured agreement with the rules for this checkpoint beside it | `explain/attribution.py`; scores from `demo/attribution_scores.json` (`ATTRIBUTION_EVAL.md`). Shown only where the rules name a right move, which is where the methods were tested |
| The same position at different stages of training | The search of the first, a middle and the last cycle of the selected seed | The same analysis with other checkpoints |
| About these models and numbers | Ratings with the three fixed opponents beside them, and how well the value head orders positions | `demo/model_card.json`, built from the baseline run by `scripts/build_demo_model_card.py` |

Blue always means the network alone and orange always means the search, on the boards, in the
table and in the chart.

Controls: seed and cycle; simulations per move (100, 400 or 1600; it was trained and rated
with 400); "Agent plays by itself as" (off, one colour to play against it, or both to watch a
game); a starting position. Clicking a square plays it for the side to move. With the keyboard:
Tab to a board, arrow keys to move over the squares, Enter to play.

## How it differs from a match

- Each position is searched from an empty tree. In a match the agent keeps the part of its
  previous search that still applies, so it has usually seen slightly more.
- Where two moves have the same number of visits, the page takes the one with the higher
  prior. A match picks between them at random.
- No noise and no temperature, the same as in the arena.

## The value is not a probability

Values are shown on the network's own scale, -1 to +1, and the page says so wherever a value
appears. The value head is overconfident and its skill beyond knowing the colour to move is
small (`BASELINE_RUN.md`), so the "About" panel gives the measure that is honest about it: how
often it orders two same-colour positions correctly on games it had not trained on. The last
cycle of each seed has no later games to be scored on; the panel then quotes the cycle before
it and says so.

## The solver

`game/threats.py` finds wins forced by a **chain of fours**: each attacking move leaves its
player one move from five, so the defender has exactly one reply, until a move makes two
threats at once or a five. It searches up to five of the attacker's moves (the final five
included) and classifies a position for the side to move, in this order:

| Kind | Meaning | "Right" moves |
|---|---|---|
| win | Five can be completed now | Those squares |
| lost | The opponent has two winning squares | none |
| block | The opponent has one winning square | That square |
| forced_win | A forced win with fours exists | Every first move of one |
| defend | The opponent would have one if it were its turn | Every move after which it no longer does (empty: lost by force) |
| none | Neither side has one, within the limit | none |

What it reports is certain: `tests/test_threats.py` replays every reported line and checks
that each defender reply was the only one that did not lose at once, and compares the solver
with a search over *all* moves (not only fours) on small boards, where for wins within two
moves they must agree exactly. What it does not see: forced wins built with open threes,
where the defender has several replies. So "none" means "nothing forced by fours", not
"nothing forced". The median position takes 0.2 ms and the slowest seen 93 ms.

In the match games of seed 2's cycle-8 model, the solver classifies about 4 positions in 10
as forced in some way, against 2 in 10 for the one-move facts alone.

## Starting positions

The six examples in `demo/examples.json` are real positions from the rating matches. Each
caption states what the rules say (tested in `tests/test_demo.py`) and what the cycle-8 model
of seed 2 does there. Those claims about the model are tested too, against the shipped
weights (`test_example_captions_state_what_the_shipped_models_do`):

| Example | What it shows |
|---|---|
| A win the first guess misses | Black wins at F1. The network puts 2% there and guesses G4. 400 simulations find the win; 100 do not; the cycle-1 model does not |
| A threat that has to be blocked | White must block at C6. The first guess is G7; the search blocks. Cycle 1 does not |
| An open position, nothing forced | After 50 simulations the most-searched move is still the first guess; by 400 it has changed |
| A forced win in three moves | Black wins with F2 (White must answer F1), then D2 makes two threats. The first guess is D6; the search plays F2. Cycle 1 does not |
| A threat the agent does not see | White must block at D8 and the cycle-8 model does not, at 400 or 1600 simulations. In the game White left it open four times and Black passed up the win three times before playing it on move 29 |
| A deeper threat it misses | If it were Black's turn, B4 would win in two; B4 is the only stop. The cycle-8 model plays H4 at 400 simulations and B4 at 1600. In the game White played H4 too, and Black never took the chance |

They were found with `debug/review_probes/tactics_by_stage_probe.py`, which samples positions
from the saved match games and searches each with cycles 1, 4 and 8 of a seed.

## What the probes counted

**The agent as it played.** `debug/review_probes/match_tactics_probe.py` checks every move the
three final models made in the rating matches (400 simulations, tree kept between moves)
against the solver. Share of positions where the move was not one the rules call right:

| Final model | Rating | One-move win | Single forced block | Forced win with fours, started | Opponent's forced win, stopped |
|---|---|---|---|---|---|
| Seed 2 | 1784 | 4.7% of 720 | 0.5% of 1211 | 4.2% of 745 | 5.0% of 1411 |
| Seed 3 | 1737 | 1.8% of 661 | 2.1% of 889 | 5.8% of 721 | 9.8% of 1241 |
| Seed 1 | 1496 | 9.8% of 573 | 3.8% of 559 | 8.1% of 542 | **30.9% of 927** |

Seed 1's final model fails to stop a forced win in almost a third of the positions where one
is coming, against 5 and 10% for the others, and the order matches the ratings. This is the
first concrete lead on why seed 1 is behind. Here each model is counted on its own games'
positions, but the gap holds when all three search the same 150 positions: seed 1 stops the
threat in 84, seeds 2 and 3 in 143 and 128 (`BASELINE_RUN.md`).

**Three stages of one seed.** `debug/review_probes/tactics_by_stage_probe.py` samples 60
positions of each kind from the games of seed 2's cycle-8 model and searches each with seed 2's
cycles 1, 4 and 8 at 400 simulations from an empty tree. Count of the 60 where the move is a
right one:

| Kind of position | | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| Win now | search | 57 | 60 | 56 |
| | first guess alone | 3 | 36 | 47 |
| Single forced block | search | 23 | 56 | 59 |
| | first guess alone | 1 | 20 | 52 |
| Forced win with fours | search | 11 | 53 | 54 |
| | first guess alone | 4 | 27 | 46 |
| Opponent's forced win to stop | search | 12 | 39 | 57 |
| | first guess alone | 7 | 20 | 47 |
| Nothing forced | search ends away from the first guess | 45 | 29 | 23 |

What this supports, and what it does not:

- **Training moves the tactics from the search into the network.** At cycle 1 the first
  guess is almost never right in any forced position, and the search only rescues the
  one-move wins. By cycle 8 the first guess alone is right in about 4 positions in 5, and the
  search overrules it less often in quiet positions too.
- **Defence is learned last.** Stopping a forced win goes 12, 39, 57 out of 60, a slower rise
  than taking one (11, 53, 54).
- **The search still matters at cycle 8**: it adds about 10 positions in 60 to the first
  guess in every forced kind.
- These are samples of 60 from one model's games, searched without the tree it would carry in
  a match. Differences of a few positions (56 against 60 on wins) are within chance.

## Design

- Stack: Streamlit, with the boards as one inline component (`demo/board.js`, `board.css`)
  because they need hover, click, keyboard control and a replay that does not rerun the page.
  The chart is Altair, which Streamlit already ships. The `demo` dependency group adds only
  Streamlit, and it is not installed by a plain `uv sync`.
- The page's accent is a neutral ink, so that no control wears blue, orange, green or red:
  those mean first guess, search, pass and fail. Theme in `.streamlit/config.toml`, light and
  dark.
- Heat scales are fixed at 0 to 100% on both boards, so a faint board means an undecided
  network and a dark square means a decided search. Squares with 5% or more are labelled.
- Checked in a browser at 1280x800, at 400 px wide and in dark mode: first screen, a played
  move, the replay, keyboard control, a finished game, self-play, no models, a damaged
  checkpoint. `tests/test_demo_app.py` runs the page headlessly in four of those states.

## Files

| File | Role |
|---|---|
| `demo/engine.py` | The readout: `Analysis`, `Snapshot`, `winning_moves`. No Streamlit |
| `game/threats.py` | The solver: `position_facts`, `forced_win`, `stopping_moves`, and the answer key (`Facts.evidence`). No model |
| `explain/attribution.py`, `explain/metrics.py` | Attribution methods and their scores (`ATTRIBUTION_EVAL.md`) |
| `demo/attribution_scores.json` | Each method's measured agreement with the rules, per checkpoint (generated) |
| `demo/models.py` | Finding checkpoints, loading them, reading the model card |
| `demo/boards.py`, `board.js`, `board.css` | What is sent to the browser and how it is drawn |
| `demo/app.py` | The page |
| `demo/examples.json` | Starting positions |
| `demo/model_card.json` | Ratings and value-head measures per checkpoint (generated) |
| `scripts/build_demo_model_card.py` | Regenerates the model card from a results folder |
| `demo/weights/` | The three shipped checkpoints, weights only |
| `scripts/export_demo_weights.py` | Writes them from full checkpoints (drops the optimizer state, leaves the weights unchanged) |

## Not in this version

- **Forced wins built with open threes.** The solver only follows chains of fours.
- **Marking the winning five** on a finished game.
- **Comparing two seeds** side by side; only cycles of one seed are compared.
- **Running anywhere but locally.** No hosting, no login, one user.

## Decided

- **Checkpoints in the repository: the bare minimum.** Three weights-only files, 4.7 MB in
  all. The other 21 checkpoints, the buffers and the match results stay out.
- **One-move misses are not being fixed.** In the rating matches the final models missed a
  one-move win in 2 to 10% of the positions that had one and a single forced block in 0.5 to
  4% (seed by seed; `debug/review_probes/match_tactics_probe.py`). The project is about
  explaining the agent, and these are the most useful
  positions the page has. Options if that changes: a rule check inside the search, or
  tactical input planes with a retrain.

## Next (agreed 2026-11-23)

1. ~~**Deeper facts from the rules.**~~ Done for chains of fours: `game/threats.py`, above.
   Open threes are left for later.
2. ~~**Attribution methods, scored.**~~ Done: `ATTRIBUTION_EVAL.md`, and the "why" section of
   the page.
3. ~~**The search tree as a tree.**~~ Done: "The search tree" on the page.
