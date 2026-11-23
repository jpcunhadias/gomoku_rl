# Changelog

## 2026-11-23

- Search tree drawn on the demo page, growing with the replay; hovering a branch shows it on
  the board (#36).
- Attribution study: five methods and two baselines scored against the solver's answer key on
  600 positions and four networks ([attribution.md](attribution.md)). The page shows the
  chosen method's map with its measured agreement. Project report added (#35).
- Forced-win solver for chains of fours (`game/threats.py`); the page marks forced wins and
  the moves that stop them, and spells out the forced line (#34).
- Demo page: first guess, search, replay, expected line, value over the game, three training
  stages; three weights-only checkpoints shipped in `demo/weights/` (#33).
- Arena option to scale a side's value inside the search; value-scale test on the final
  models (#31). Lock file updated for security advisories (#32).

## 2026-11-22

- Baseline run: 3 seeds × 8 cycles × 400 games at 400 simulations, round robin of all cycles,
  one rating scale for the 24 checkpoints ([agent.md](agent.md)).
- Value-head measures that knowing the colour to move cannot satisfy (concordance, skill
  over colour). Parallel self-play (`--self_play_workers`) (#30).

## 2026-11-21

- Audit of the original pipeline ([history/audit-2026-11.md](history/audit-2026-11.md)). The
  tree search chose the opponent's best moves; five further defects were found.
- Fixes: search value sign, untempered policy targets, root noise on every move, draws kept,
  sampler labels, arena noise. Reference configuration `configs/az_reference.py`.
- Evaluation rebuilt: generated openings played once per colour, score with draws as half and
  an interval over opening pairs, fixed opponents (random, tactical, search without network).
- Training sized in passes over the data, hold-out by game, early stopping, all eight board
  symmetries, weight decay on the whole network (#29).

## Before 2026-11-21

Cycles 1 and 2 of the original pipeline, a temperature and Dirichlet-noise sweep, and a first
attribution pass. All were run with the search's value sign reversed, so their results do not
measure playing strength. Their write-ups are at the git tag `pre-audit-docs`.
