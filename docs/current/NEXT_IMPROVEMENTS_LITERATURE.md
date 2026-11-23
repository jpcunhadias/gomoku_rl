# What to try next: literature check (2026-11-21)

**Status**: a targeted search, not a survey. It was aimed at the two problems the local runs
found (`../archive/TRAINING_LENGTH_CALIBRATION.md`): the network learns line patterns slowly from a few
hundred games, and cold-start data gives the value head little to learn from. Sources were
opened live unless listed under "Could not verify". Nothing here has been tried in this repo.

**Short version**

- The scale is the first thing to fix: every reference that reports a competent agent used far
  more games than a few hundred per cycle. The smallest claim for this exact game is
  2,000-3,000 games at 400 simulations.
- Of the changes with evidence behind them, tactical input planes are the cheapest and aim
  most directly at the slow line-pattern learning. More games per unit of compute comes next.
- A Gomoku-specific architecture is **not** supported as a sample-efficiency fix, and neither
  is warm-starting the first cycles.

## Ranked shortlist

| # | Change | Targets | Evidence | Effort here | Main risk |
|---|---|---|---|---|---|
| 1 | Tactical input planes: per side, squares that complete five (optionally open four), plus a last-move plane | Slow line-pattern learning | KataGo ablation in Go: removing game-specific features and pass optimisations cost 1.55x training time. AlphaGo supervised: 4, 12, 48 planes gave 47.6, 54.7, 55.4% policy accuracy. KataGomo feeds solver results as inputs (no ablation). | Small: widen the first conv, compute planes in the encoder | No Gomoku ablation exists. Search already finds one-move wins, so the gain may show in value accuracy but not in strength. No longer "zero knowledge". |
| 2 | Auxiliary head on a target derived from the rest of the game (squares of the final winning line, or the opponent's next move) | Slow line-pattern learning; cold-start value signal | KataGo ablation: removing ownership and score targets cost 1.65x, its largest single factor; removing the opponent-reply target cost 1.30x | Small to medium: one head, one loss term, store the final line per game | An analogy only; nothing measured for Gomoku. A threat map of the *current* board adds no outcome information. |
| 3 | Playout-cap randomisation, or simply fewer simulations and more games | Too few games; cold-start value signal | KataGo ablation: 1.37x, better than any fixed cap from 100 to 600. Wang et al. 2020: on small boards, outer iterations matter more than simulations or epochs. | Small to medium | From a 100-simulation baseline the fast search may add little over the prior. MiniZero found no clear win at equal wall-clock on 8x8 Othello. |
| 4 | Learning-rate warm-up and decay, plus averaged weights (EMA/SWA) for evaluation and self-play | Instability | Used widely without ablation: AlphaZero step schedule, KataGo reduced early rate and snapshot EMA, Lc0 warm-up and steps | Small | Smooths the symptom, not the cause. Interacts with early stopping on a noisy held-out metric. |
| 5 | Mix the search value q into the value target | Cold-start value signal; instability | Willemsen et al. 2021: several mixed targets beat plain z on Connect Four and Breakthrough. Lc0 ships the option, off by default. | Small: store root Q | At cold start q comes from an untrained network: lower variance, no new signal. |
| 6 | Warm start with rollouts or RAVE in the first iterations | Cold-start value signal | Wang, Preuss, Plaat 2020: ablation on 6x6 Gobang, Othello, Connect Four | Medium | The authors' follow-up found Gobang benefits least and dropped it. |

## Reference budgets

| Source | Game | Sims per move | Self-play games | Claimed result |
|---|---|---|---|---|
| junxiaosong/AlphaZero_Gomoku README | 6x6 four-in-a-row | 400 | 500-1,000 | "reasonably good model" |
| same | **8x8 five-in-a-row** | 400 | **2,000-3,000** | "good model" (about two days on one PC) |
| Wang et al. (2019, 2020) | 6x6 Othello, Gobang, Connect Four | 100 | 5,000 (100 iterations of 50) | relative Elo only |
| AlphaZero.jl tutorial | Connect Four | 600 | 75,000 | beats a minimax baseline, still imperfect |
| MiniZero | 9x9 Go, 8x8 Othello | 200 | 600,000 | Elo curves |
| Zhang and Yu, book chapter code | 11x11 Gomoku | 400 | about 100,000 | qualitative |
| KataGo | 19x19 Go | 600-1,000 / 100-200 | 4.2 million | superhuman |

This project's local runs used 500 and 300 games.

## Notes that change earlier assumptions

- **Rapfi / Mixnet is an inference-speed result, not a learning-speed one.** It is trained
  supervised on 30.8 million positions with distillation from a ResNet; at a fixed node count
  its value loss sits between two small ResNets and its policy loss is worse. Its Elo advantage
  is at fixed move time on CPU. It would not help a pipeline that calls the network once per
  position on a GPU.
- **Warm start is weakest on the game closest to this one.** In the 2021 follow-up the adaptive
  switch fired at the first iteration for Gobang: short, wide games reach terminal states early,
  so plain MCTS already sees true results.
- **The colour problem is known.** AlphaGomoku reports that Black winning far more often "will
  easily corrupt the value branch", and used separate networks per colour and a decay of the
  outcome with distance from the end.
- **Training reuse.** KataGo recommends about 4 training samples per new self-play position and
  warns that much more risks overfitting; OpenSpiel's example defaults to a reuse of 4. The
  reference config's cap of 6 passes with early stopping is in that range.
- **A cheap stabiliser**: junxiaosong adapts the learning rate to keep the KL between the
  policy before and after an update near a target (0.02).

## Sources

- Wu (2019). Accelerating Self-Play Learning in Go. https://arxiv.org/abs/1902.10565
- Silver et al. (2016). Mastering the game of Go with deep neural networks and tree search.
  Nature 529. https://doi.org/10.1038/nature16961
- Silver et al. (2017). Mastering Chess and Shogi by Self-Play with a General Reinforcement
  Learning Algorithm. https://arxiv.org/abs/1712.01815
- Jin, Duan, Hang (2025). Rapfi: Distilling Efficient Neural Network for the Game of Gomoku.
  https://arxiv.org/abs/2503.13178 ; trainer https://github.com/dhbloo/pytorch-nnue-trainer
- KataGomo. https://github.com/hzyhhzy/KataGomo
- junxiaosong/AlphaZero_Gomoku. https://github.com/junxiaosong/AlphaZero_Gomoku
- KataGo methods and self-play training notes.
  https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md ;
  https://github.com/lightvector/KataGo/blob/master/SelfplayTraining.md
- Willemsen, Baier, Kaisers (2021). Value targets in off-policy AlphaZero: a new greedy backup.
  Neural Computing and Applications 34. https://doi.org/10.1007/s00521-021-05928-5
- Lc0 training code and example config. https://github.com/LeelaChessZero/lczero-training
- Wang, Preuss, Plaat (2020). Warm-Start AlphaZero Self-Play Search Enhancements. PPSN 2020.
  https://arxiv.org/abs/2004.12357 ; follow-up https://arxiv.org/abs/2105.06136
- Wang, Emmerich, Preuss, Plaat (2020). Analysis of Hyper-Parameters for Small Games:
  Iterations or Epochs in Self-Play? https://arxiv.org/abs/2003.05988 ;
  (2019) https://arxiv.org/abs/1903.08129
- Xie, Fu, Yu (2018). AlphaGomoku. https://arxiv.org/abs/1809.10595
- Danihelka, Guez, Schrittwieser, Silver (2022). Policy improvement by planning with Gumbel.
  ICLR 2022. https://openreview.net/forum?id=bERaNdoegnO
- Wu et al. MiniZero. https://arxiv.org/abs/2310.11305
- Liang et al. (2023). AlphaZero Gomoku. https://arxiv.org/abs/2309.01294
- AlphaZero.jl Connect Four tutorial.
  https://jonathan-laurent.github.io/AlphaZero.jl/stable/tutorial/connect_four/
- OpenSpiel AlphaZero example.
  https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/examples/alpha_zero.py
- Kong, Ram, Yu (2026). https://arxiv.org/abs/2607.08984 (preprint; oracle-derived auxiliary
  policy loss on Connect Four and Chomp)

## Could not verify

- No paper was found that ablates tactical input planes or a threat-map auxiliary head for
  Gomoku specifically. Rows 1 and 2 rest on Go evidence and on what Gomoku engines do.
- Liang et al. 2023 gives no usable game or simulation counts.
- OpenSpiel's documentation gives no Connect Four budget or strength figure.
- The Gumbel paper's PDF and the Willemsen article page were blocked; only the abstract and
  slides, and the repository record, were read. No per-simulation-count numbers are quoted.
- The claim that averaging z and q helped on Connect Four in Oracle's "Lessons from AlphaZero"
  posts comes from a search snippet only.
- The venue of the adaptive warm-start follow-up is not on its arXiv page; it is cited as a
  preprint.
