# The demo page

```bash
make demo        # http://localhost:8501
```

The page shows what a move is made of. It displays only quantities the agent's choice is
computed from, so they cannot disagree with what it plays, and puts them next to facts that
follow from the rules alone, so it is visible when the agent is wrong.

## Checkpoints

Three checkpoints ship with the repository in `demo/weights/`: one training run (seed 2) at
cycles 1, 4 and 8, weights only, 1.6 MB each. The page uses the first of these that holds
checkpoints: the folder in `GOMOKU_DEMO_MODELS`, `checkpoints/server_baseline_2026-11-21/models/`,
`checkpoints/models/`, `demo/weights/`. With all 24 baseline checkpoints every seed and cycle
can be chosen. `scripts/export_demo_weights.py` writes weights-only copies of full
checkpoints.

## What is on the page

| Part | What it shows | Computed from |
|---|---|---|
| First guess (blue) | The network's policy over the empty squares | One forward pass, masked to legal moves, as the search receives it |
| After search (orange) | Share of the simulations that started with each move | The root's visit counts |
| Numbered stones | The expected line: most-searched move, most-searched reply, and so on | The same tree, up to six moves, stopping where a reply has under 2% of the budget |
| Replay and slider | The search after every 1/16 of the budget | Snapshots taken while it ran |
| The search tree | The busiest branches, one column per move ahead; node size and line width by simulations; the expected line in orange | `Analysis.tree`: at most 5, 3, 2, 2 children at successive depths, each with at least 2% of the budget |
| Marked squares and the sentence under the boards | What the rules settle (see "The solver"), with the forced line spelled out and whether the agent's move agrees | `game.threats.position_facts` |
| Squares it searched most | First guess, search share and value for each candidate | Value is minus the child's Q: a child stores its value for the player who moves there |
| Value over the game | The network's value and the search's value of every position, up meaning good for Black | |
| Why the network wants the right move | One attribution method's credit per stone (violet supports the move, grey works against it), the answer-key stones ringed, and the method's measured agreement with the rules for this checkpoint | `explain/attribution.py`, `demo/attribution_scores.json` ([attribution.md](attribution.md)); shown only where the rules name a right move |
| The same position at three stages | The search of the first, a middle and the last cycle of the selected run | |
| About these models | Ratings next to the fixed opponents, and how well the value head orders positions | `demo/model_card.json`, built by `scripts/build_demo_model_card.py` |

Blue always means the network alone and orange the search. Values are shown on the network's
scale from −1 to +1 and are not probabilities; the value head is overconfident
([agent.md](agent.md)).

Controls: training run and cycle, simulations per move (100, 400 or 1600; training used
400), whether the agent plays by itself as one colour, both or neither, and a starting
position. Clicking a square plays it. Hovering a branch of the tree draws it on the board;
clicking a first move plays it. With the keyboard: Tab to a board or the tree, arrow keys to
move, Enter to play.

Each position is searched from an empty tree, whereas in a match the agent keeps the part of
its previous search that still applies. Ties in visits go to the move with the higher prior;
a match breaks them at random. There is no noise or temperature, as in the arena.

## The solver

`game/threats.py` finds wins forced by a chain of fours. A four leaves its player one move from
five, so the defender has exactly one reply; the chain ends when a move makes two threats at
once, or five. The search goes up to five of the attacker's moves, the final five included,
and classifies a position for the side to move, in this order:

| Kind | Meaning | Right moves |
|---|---|---|
| `win` | Five can be completed now | Those squares |
| `lost` | The opponent has two winning squares | None |
| `block` | The opponent has one winning square | That square |
| `forced_win` | A forced win with fours exists | Every first move of one |
| `defend` | The opponent would have one if it were its turn | Every move after which it no longer does |
| `none` | Neither side has one within the limit | None |

It also returns the answer key used to score explanations: the stones already on the board
that the forced play builds on.

Everything it reports is certain. The tests replay every reported line and check that each
defender reply was the only one that did not lose at once, compare it with a search over all
moves on small boards (for wins within two moves the two must agree exactly), and check with
the board's own rules that removing the answer-key stones removes the threat. It does not see
forced wins built with open threes, where the defender has several replies, so `none` means
nothing forced by fours. A typical position takes 0.2 ms, the slowest seen 93 ms.

In the final model's games the solver settles about 4 positions in 10, against 2 in 10 for
one-move wins and blocks alone.

## Example positions

`demo/examples.json` holds six real positions from the rating matches. Their captions state
what the rules say and what the shipped models do there, and both are tested
(`tests/test_demo.py`).

| Example | What happens |
|---|---|
| A win the first guess misses | Black wins at F1. The network puts 2% there and guesses G4; 400 simulations find the win, 100 do not, nor does cycle 1 |
| A threat that has to be blocked | White must block at C6. The first guess is G7; the search blocks; cycle 1 does not |
| A forced win in three moves | Black wins with F2 (White must answer F1), then D2 makes two threats. The first guess is D6; the search plays F2 |
| An open position, nothing forced | After 50 simulations the search still prefers the first guess, F6; by 400 it plays D5 |
| A threat the agent does not see | White must block at D8; the cycle-8 model does not, at 400 or 1600 simulations |
| A deeper threat it misses | If it were Black's turn, B4 would win in two, and B4 is the only stop. The model plays H4 at 400 simulations and B4 at 1600 |

## Tactics by training stage

`debug/review_probes/tactics_by_stage_probe.py` samples positions of each kind from the
final model's games and searches them with cycles 1, 4 and 8 at 400 simulations. Count of 60
where the move is a right one:

| Kind | | Cycle 1 | Cycle 4 | Cycle 8 |
|---|---|---|---|---|
| Win now | search | 57 | 60 | 56 |
| | first guess alone | 3 | 36 | 47 |
| Forced block | search | 23 | 56 | 59 |
| | first guess alone | 1 | 20 | 52 |
| Forced win with fours | search | 11 | 53 | 54 |
| | first guess alone | 4 | 27 | 46 |
| Threat to stop | search | 12 | 39 | 57 |
| | first guess alone | 7 | 20 | 47 |
| Nothing forced | search ends away from the first guess | 45 | 29 | 23 |

At cycle 1 the network's first guess is almost never right in a forced position and the search
does the tactical work; by cycle 8 the first guess alone is right about 4 times in 5. Defence
is learned last. Differences of a few positions out of 60 are within chance.

`debug/review_probes/match_tactics_probe.py` checks the moves the final models actually played
in the rating matches. The final models missed a one-move win in 2–10% of the positions that
had one, depending on the run, and a single forced block in 0.5–4%. This was left as it is:
the misses are the most useful positions for explaining the agent. A rule check inside the
search, or tactical input planes with a retrain, would remove most of them.

## Implementation

Streamlit, with the boards and the tree drawn by one inline component (`demo/board.js`,
`demo/board.css`) so that hover, click, keyboard control and the replay work without rerunning
the page. The chart is Altair. The theme (`.streamlit/config.toml`) uses a neutral accent so
that no control takes blue, orange, green or red, which carry meaning on the page.
`tests/test_demo_app.py` runs the page headlessly with models, without models, through a few
moves and with a damaged checkpoint.

| File | Role |
|---|---|
| `demo/engine.py` | The readout: `Analysis`, `Snapshot`, the tree. No Streamlit |
| `demo/models.py` | Finding and loading checkpoints, the model card |
| `demo/boards.py`, `board.js`, `board.css` | What is sent to the browser and how it is drawn |
| `demo/app.py` | The page |
| `demo/examples.json` | Example positions |
| `demo/model_card.json`, `demo/attribution_scores.json` | Generated numbers shown on the page |
| `demo/weights/` | The shipped checkpoints |

Not covered: forced wins built with open threes, marking the winning five on a finished game,
comparing two runs side by side, and anything beyond a single local user.
