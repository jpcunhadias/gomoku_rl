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
2. **Facts from the rules.** Squares where the side to move wins at once, and squares where
   the opponent would. These use no model. Under the boards the page says whether the agent's
   move takes the win or makes the block.

Whether the agent is *right* is then visible instead of assumed.

## What is on the page

| Part | What it shows | Where the number comes from |
|---|---|---|
| First guess (blue board) | Share of the network's policy on each empty square | One forward pass, masked to legal moves and renormalised, as the search sees it |
| After search (orange board) | Share of the simulations that started with each move | Root children's visit counts in `mcts/mcts.py` |
| Numbered stones | The expected line: most-searched move, most-searched reply, and so on | The same tree. It stops at six moves, or where a reply has fewer visits than 1/50 of the budget (at least 3) |
| Search slider and "Replay the search" | The orange board after every 1/16 of the budget | Snapshots taken while the search ran; the replay shows them again, it is not a second search |
| "win" / "block" squares, and the sentence under the boards | One-move wins and forced blocks | `demo.engine.winning_moves`: the rules only |
| Squares it searched most | First guess, search share and the search's value per move | The value is `-child.Q`: a child's Q is kept for the player who moves next |
| Value estimate over the game | The network's value and the search's value of each position, turned so that up is good for Black | `Snapshot.net_value` and the root's Q |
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

## Starting positions

The four examples in `demo/examples.json` are real positions from the rating matches. Each
caption states what the rules say (tested in `tests/test_demo.py`) and what the cycle-8 model
of seed 2 does there. Those claims about the model are tested too, against the shipped
weights (`test_example_captions_state_what_the_shipped_models_do`):

| Example | What it shows |
|---|---|
| A win the first guess misses | Black wins at F1. The network puts 2% there and guesses G4. 400 simulations find the win; 100 do not; the cycle-1 model does not |
| A threat that has to be blocked | White must block at C6. The first guess is G7; the search blocks. Cycle 1 does not |
| An open position, nothing forced | After 50 simulations the most-searched move is still the first guess; by 400 it has changed |
| A threat the agent does not see | White must block at D8 and the cycle-8 model does not, at 400 or 1600 simulations. In the game White left it open four times and Black passed up the win three times before playing it on move 29 |

They were found with `debug/review_probes/tactics_by_stage_probe.py`, which samples positions
from the saved match games and searches each with cycles 1, 4 and 8 of a seed.

## What the probe counted

`uv run python debug/review_probes/tactics_by_stage_probe.py checkpoints/server_baseline_2026-11-21`
sampled 170 positions from the 7 match files that seed 2's cycle-8 model played in, and
searched each with seed 2's cycles 1, 4 and 8 at 400 simulations from an empty tree:

| Positions | | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| 40 where the side to move can win at once | search plays a winning square | 38 | 40 | 37 |
| | first guess alone is one | 3 | 25 | 33 |
| 70 where exactly one square must be blocked | search blocks | 27 | 64 | 70 |
| | first guess alone blocks | 1 | 23 | 60 |
| 60 with neither | search ends on a different square from the first guess | 52 | 39 | 23 |

What this supports, and what it does not:

- The network's first guess gets much better at one-move tactics with training (1 block in 70
  at cycle 1, 60 at cycle 8). In cycle 1 the search does nearly all of the tactical work; by
  cycle 8 the network does most of it and the search overrules it less often.
- The final model still misses things a one-move lookahead would catch: 3 wins in 40 here, and
  the fourth example. Tactical input planes (`NEXT_IMPROVEMENTS_LITERATURE.md`) are aimed at
  exactly this.
- These are small samples from games the cycle-8 model itself played, searched without the
  tree it would have carried over in a match. They describe those positions; they are not a
  measured error rate, and cycle 8 scoring below cycle 4 on wins (37 against 40) is within
  what 40 positions can produce by chance.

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
| `demo/models.py` | Finding checkpoints, loading them, reading the model card |
| `demo/boards.py`, `board.js`, `board.css` | What is sent to the browser and how it is drawn |
| `demo/app.py` | The page |
| `demo/examples.json` | Starting positions |
| `demo/model_card.json` | Ratings and value-head measures per checkpoint (generated) |
| `scripts/build_demo_model_card.py` | Regenerates the model card from a results folder |
| `demo/weights/` | The three shipped checkpoints, weights only |
| `scripts/export_demo_weights.py` | Writes them from full checkpoints (drops the optimizer state, leaves the weights unchanged) |

## Not in this version

- **Attribution methods** (gradients, SHAP, occlusion). Deliberately left out until there is a
  test of whether they are true for this agent; the "win" and "block" facts are the start of
  such a test.
- **The search tree as a tree.** Only the root's children and one line are shown.
- **Threats deeper than one move** (open threes, double threats).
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

## Next (agreed 2026-11-23, not started)

1. **Deeper facts from the rules.** A small exact solver for forced sequences (fours, open
   threes, double threats), so that more positions than the one-move ones have a certain
   answer to hold the agent against.
2. **Attribution methods, scored.** Gradients, occlusion and SHAP come back, each tested first:
   in a forced-block position the stones that matter are known, so a method can be scored on
   how often it points at them, with a random-weights network as a control. The page shows a
   heatmap together with its measured reliability.
3. **The search tree as a tree.** The main branches with their visits and values, growing
   during the replay.
