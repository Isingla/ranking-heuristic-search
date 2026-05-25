# Self-Supervised Rubik's Cube Solver

i trained a neural network to solve the rubik's cube without ever telling it how far any state is from solved. it only sees pairs of states where one is closer than the other. from millions of these comparisons it learns to output a score h(state) that guides A* search to the solution.

**100% solve rate at God's Number (d=20) — the maximum possible scramble distance.**

trained in ~4 hours on a single RTX 4090. no pre-computed solutions. no oracle solver.

## results

| depth | solve rate | avg nodes expanded |
|-------|-----------|-------------------|
| d=5   | 100%      | 4                 |
| d=7   | 100%      | 6                 |
| d=8   | 100%      | 8                 |
| d=10  | 100%      | 413               |
| d=12  | 100%      | 1,978             |
| d=15  | 100%      | 46,723            |
| d=17  | 100%      | 116,771           |
| d=20  | **100%**  | **174,603**       |

at d=8 the search only expands 8 nodes. thats basically walking straight to the solution with zero backtracking. the heuristic is acting like a near-perfect oracle at shallow depths.

## how is this different from DeepCubeA

DeepCubeA (the previous state of the art) needs an optimal solver to pre-compute exact distances for millions of training states. thats billions of CPU hours of pre-computation.

this approach generates training data for free — just scramble from the solved state and record the trajectory. the network only sees "this state is farther than that state." no exact distances. no oracle.

same 100% solve rate. single consumer GPU. 4 hours.

## how it works

### architecture
- MLP encoder with 54 learned sticker gates
- backbone: 324 → 3072 → 1536 → 512 → 256 with LayerNorm and GELU
- value head: 256 → 512 → 256 → 1 (outputs a single h value)
- ~6.9M parameters total

### training signal
self-supervised pairs from scramble trajectories. each pair says "state A is farther from solved than state B." thats the only signal.

### the key insight (loss function)
the breakthrough was switching from MSE to ranking loss. A* search only needs correct ordering of states — it doesnt care about exact distances. so instead of training the network to predict "this state is 7.3 moves away" (hard), we train it to predict "this state is farther than that state" (much easier).

from the [Chrestien et al. NeurIPS 2023 paper](https://arxiv.org/abs/2311.07396): ranking losses consistently outperform MSE for search heuristics.

this single change took solve rate from **0% to 100%** at d=8 with the same architecture and data.

the full loss has three parts:
- **ranking loss** (weight 1.0) — h(far) should be bigger than h(closer) by a margin
- **VICReg** (weight 0.1) — prevents the network from collapsing (mapping everything to the same point)
- **soft regression** (weight 0.01) — keeps h values in a reasonable numerical range

### sticker gates (cool interpretability finding)
the network has 54 learnable gates, one per sticker. after training they converged to this pattern on every face:

```
0.35  0.66  0.35      corner  EDGE   corner
0.66  0.00  0.66      EDGE   center  EDGE
0.35  0.66  0.35      corner  EDGE   corner
```

center stickers got gated to 0.00 — completely off. the network figured out on its own that centers never move on a rubik's cube. nobody told it that.

## how to run

### train
```bash
python train.py
```

runs on CPU (slow but works) or GPU. for the full v4 model with curriculum training see `experiments/`.

### requirements
```
numpy
torch
```

## file structure
```
├── README.md          
├── cube_env.py        # rubik's cube environment
├── train.py           # model + losses + training loop
├── experiments/       # v1 through v4, the full development story
│   ├── README.md      # explains what changed at each step and why
│   ├── v1_jepa_mse.py
│   ├── v1b_sticker_gates.py
│   ├── v2_ranking_324k.py
│   ├── v3_ranking_1.2m.py
│   └── v4_ranking_6.9m.py
└── results/
    ├── log.txt        # v4 training log
    └── gate_values.npy
```

## the scaling story

| version | params | what changed | 100% solve ceiling | d=20 rate |
|---------|--------|-------------|-------------------|-----------|
| v1 (JEPA) | 324K | original MSE approach | d=5 | — |
| v2 | 324K | switched to ranking loss | d=10 | 0% |
| v3 | 1.2M | wider network, deeper training | d=12 | 27% |
| v4 | 6.9M | curriculum training | **d=20** | **100%** |

same loss function from v2 onward. same training procedure. only scale and curriculum changed. check `experiments/README.md` for the full story of how i got from v1 to v4.

## references

- Chrestien et al. ["Optimize Planning Heuristics to Rank, not to Estimate Cost-to-Goal"](https://arxiv.org/abs/2311.07396) (NeurIPS 2023)
- Agostinelli et al. ["Solving the Rubik's Cube with Deep Reinforcement Learning and Search"](https://www.nature.com/articles/s42256-019-0070-z) (Nature Machine Intelligence, 2019)
- Bardes et al. ["VICReg: Variance-Invariance-Covariance Regularization"](https://arxiv.org/abs/2105.04906) (ICLR 2022)

## author

Ishaan Singla — CS undergrad, Michigan State University
