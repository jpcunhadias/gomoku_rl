# Possible extensions

None of these has been started.

## Explanations

- **Open threes in the solver.** The solver follows chains of fours only, so about 6 positions
  in 10 have no answer key. Threat-space search with open threes would cover more positions;
  defences against an open three are several moves, which makes the search slower and the key
  less sharp.
- **The attribution study on more networks.** Repeat it on seeds 1 and 3, and on the value head
  as well as the policy. Seed 1 is the interesting case: it defends poorly
  ([agent.md](agent.md)), and maps of its network in defend positions may show what it misses.

## The agent

From a literature check of what has been shown to help small AlphaZero-style agents learn
faster. The smallest published budget for this game (8×8, five in a row) is 2,000–3,000
games at 400 simulations, the scale of the baseline run.

| Change | What it targets | Evidence | Risk |
|---|---|---|---|
| Tactical input planes: per side, squares that complete five (optionally open fours), plus the last move | Slow learning of line patterns; the one-move misses | KataGo: removing game-specific input features cost 1.55× training time in Go. AlphaGo: 4, 12, 48 planes gave 47.6, 54.7, 55.4% policy accuracy | No Gomoku ablation exists; the agent is no longer "zero knowledge" |
| An auxiliary head trained on a target from the rest of the game (the final winning line, or the opponent's next move) | Slow line-pattern learning; weak value signal early | KataGo: removing ownership and score targets cost 1.65×, removing the opponent-reply target 1.30× | An analogy from Go only |
| Playout-cap randomisation, or fewer simulations and more games | Too few games per cycle | KataGo: 1.37×; Wang et al. 2020: on small boards, iterations matter more than simulations or epochs | MiniZero found no clear win at equal wall-clock on 8×8 Othello |
| Learning-rate warm-up and decay, averaged weights for self-play | Unstable training | Standard in AlphaZero, KataGo and Lc0, without ablations | Treats the symptom |
| Mix the search value into the value target | Weak value signal | Willemsen et al. 2021 on Connect Four and Breakthrough | At cold start the search value comes from an untrained network |

Not supported as a learning-speed fix: Gomoku-specific architectures such as Rapfi's Mixnet
(an inference-speed result, trained supervised on 30.8 million positions), and warm-starting
the first cycles with rollouts (its authors found Gobang benefits least).

The value head's colour problem is known: AlphaGomoku reports that Black winning far more often
"will easily corrupt the value branch".

## Sources

- Wu, Accelerating Self-Play Learning in Go (KataGo), 2019. https://arxiv.org/abs/1902.10565
- Silver et al., Mastering the game of Go with deep neural networks and tree search, Nature
  529, 2016.
- Silver et al., A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play, Science 362, 2018.
- Jin, Duan and Hang, Rapfi, 2025. https://arxiv.org/abs/2503.13178
- junxiaosong/AlphaZero_Gomoku. https://github.com/junxiaosong/AlphaZero_Gomoku
- Willemsen, Baier and Kaisers, Value targets in off-policy AlphaZero, Neural Computing and
  Applications 34, 2021.
- Wang, Preuss and Plaat, Warm-Start AlphaZero Self-Play Search Enhancements, PPSN 2020.
  https://arxiv.org/abs/2004.12357
- Wang, Emmerich, Preuss and Plaat, Analysis of Hyper-Parameters for Small Games, 2020.
  https://arxiv.org/abs/2003.05988
- Xie, Fu and Yu, AlphaGomoku, 2018. https://arxiv.org/abs/1809.10595
- Wu et al., MiniZero. https://arxiv.org/abs/2310.11305
