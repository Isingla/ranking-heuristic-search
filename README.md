# Self-Supervised Rubik's Cube Solver

> ## Results withdrawn — 2026-07-16
>
> **The cube environment in this repo was not a correct Rubik's Cube.**
>
> `cube_env.py` wired the D face to the *top* rows of the left, right, and back
> faces instead of the bottom rows, so U and D fought over nine stickers
> (33-38, 45-47). Turning the bottom layer moved stickers in the top layer,
> which is physically impossible.
>
> Ten of the twelve adjacent face pairs were mis-wired. Diagnostics on the
> original code:
>
> | check | this repo | real cube |
> |---|---|---|
> | order of `(R U R' U')` | 39 | 6 |
> | order of `(R U)` | 126 | 105 |
> | U and D commute | no | yes |
>
> The training code, architecture, and losses were fine. The network learned
> a real heuristic — for a valid 54-sticker permutation puzzle that is not a
> Rubik's Cube. **Every previously reported solve rate is therefore
> uninterpretable and has been removed**, including the headline "100% at
> God's Number", the depth table, the v1-v4 scaling story, and the DeepCubeA
> comparison.
>
> Nothing here caught it because every test you would naturally write still
> passed: each move was a valid permutation, every quarter turn had order 4,
> centers never moved, and each move displaced exactly 20 stickers. Those
> checks confirm each move is a sensible permutation. They never check that
> the faces are wired to *each other* correctly.
>
> Environment is being rebuilt from geometry and results will be re-run. This
> notice comes down when there are honest numbers to replace it.

## what this is

A neural network trained to guide A* search, without ever being told how far
any state is from solved. It only sees pairs of states where one is closer
than the other. From those comparisons it learns a score `h(state)`.

The point of the approach: DeepCubeA needs an optimal solver to precompute
exact distances for millions of training states. This method generates
training data for free — scramble from solved and record the trajectory. The
network only learns ordering, not distance.

Whether that works as well is exactly what the re-run will establish. It has
not been established here.

## method

**architecture** — MLP encoder with 54 learned sticker gates; backbone
324 -> 3072 -> 1536 -> 512 -> 256 with LayerNorm and GELU; value head
256 -> 512 -> 256 -> 1. 6.9M parameters.

**training signal** — self-supervised pairs from scramble trajectories. Each
pair says "state A is farther from solved than state B."

**loss** — ranking loss (weight 1.0) so `h(far) > h(closer)` by a margin;
VICReg (0.1) to prevent representation collapse; soft regression (0.01) to
keep `h` in a sane numeric range.

The core idea, from Chrestien et al. (NeurIPS 2023): A* only needs the
correct *ordering* of states, not exact distances. Training to rank is an
easier problem than training to estimate cost-to-goal.

## known issues being fixed

- `cube_env.py` — face adjacency wrong (see above). Being rebuilt from 3D
  geometry rather than hand-written index tables, with group-theoretic tests.
- `scramble()` — applies random moves with no check that consecutive moves
  avoid the same face, so they cancel (`U` then `U'`) or combine (`U` then
  `U2`). Scramble depth was never distance from solved. Being replaced with
  canonical scrambling.
- **no search code** — the results table was produced by an A* implementation
  that was never committed. An `eval.py` is being added so the table can be
  regenerated from a checkpoint.
- `train.py` — `max_depth` hardcoded to 10, and no device handling, so it
  cannot use a GPU despite the instructions saying otherwise.

## references

- Chrestien et al. [Optimize Planning Heuristics to Rank, not to Estimate Cost-to-Goal](https://arxiv.org/abs/2311.07396) (NeurIPS 2023)
- Agostinelli et al. [Solving the Rubik's Cube with Deep Reinforcement Learning and Search](https://www.nature.com/articles/s42256-019-0070-z) (Nature Machine Intelligence, 2019)
- Bardes et al. [VICReg](https://arxiv.org/abs/2105.04906) (ICLR 2022)

## author

Ishaan Singla — CS undergrad, Michigan State University
