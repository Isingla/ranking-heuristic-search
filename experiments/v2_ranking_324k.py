"""
JEPA Rubik's Cube — Ranking Loss + VICReg (v2)
================================================
Based on NeurIPS 2023 "Optimize Planning Heuristics to Rank,
not to Estimate Cost-to-Goal" (Chrestien et al.)

Key insight: A* doesn't need exact distances. It needs correct RANKING.
MSE over 64-dim embeddings is unnecessarily hard. A margin ranking loss
on a scalar heuristic is both easier to optimize and better for search.

What's new vs. v1 (gated JEPA):
  1. RANKING LOSS — learn h(far) > h(closer), not exact embeddings
  2. VICReg — variance/covariance regularization prevents collapse
     without needing EMA target encoder
  3. Scalar heuristic output — A* uses h(state) directly, no
     embedding-distance computation at inference
  4. Kept sticker gates — interpretability for free

Architecture:
  Encoder:  324 → [gated stickers] → 512 → 256 → 64 (embedding)
  Value head: 64 → 128 → 1 (scalar heuristic for A*)
  Total: ~330K params

Loss = ranking_loss + λ_vic * vicreg_loss + λ_reg * soft_regression_loss

Usage:
    python jepa_rank_v2.py                # auto-detect GPU/CPU
    python jepa_rank_v2.py --device cpu   # ~3-4 hrs
    python jepa_rank_v2.py --device cuda  # ~20 min on 4090

Outputs: jepa_rank_results/
"""

import sys, os, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/workspace/moonshot_v2')
from cube_env import (
    MOVE_PERMS, apply_move, SOLVED, NUM_MOVES,
    scramble, state_to_onehot, is_solved, get_neighbors
)

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

class RankEncoder(nn.Module):
    """
    Encoder with sticker gates + scalar value head.
    Outputs both a 64-dim embedding (for VICReg) and a scalar h-value (for A*).
    """
    def __init__(self, embed_dim=64):
        super().__init__()
        # Learned sticker gates
        self.sticker_gates = nn.Parameter(torch.zeros(54))

        # Backbone: 324 → 64-dim embedding
        self.backbone = nn.Sequential(
            nn.Linear(324, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, embed_dim),
        )

        # Value head: 64-dim → scalar heuristic
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        # Gate stickers
        x = x.view(-1, 54, 6)
        g = torch.sigmoid(self.sticker_gates).unsqueeze(0).unsqueeze(-1)
        x = x * g
        x = x.view(-1, 324)

        # Embedding + scalar
        emb = self.backbone(x)
        val = self.value_head(emb).squeeze(-1)  # (batch,)
        return emb, val

    def get_gate_values(self):
        with torch.no_grad():
            return torch.sigmoid(self.sticker_gates).cpu().numpy()

    def heuristic(self, x):
        """Inference-only: just return scalar h-value."""
        _, val = self.forward(x)
        return val


# ---------------------------------------------------------------------------
# VICReg Loss
# ---------------------------------------------------------------------------

def vicreg_loss(z1, z2, lam_var=25.0, mu_cov=1.0, nu_inv=25.0):
    """
    VICReg: Variance-Invariance-Covariance Regularization.
    z1, z2: (batch, embed_dim) — embeddings of paired states.

    - Invariance: MSE between paired embeddings (states that are
      one step apart should have SIMILAR but not identical embeddings)
    - Variance: each embedding dimension should have std >= 1 across batch
    - Covariance: embedding dimensions should be decorrelated
    """
    batch_size, dim = z1.shape

    # --- Invariance: paired states should be close ---
    inv_loss = F.mse_loss(z1, z2)

    # --- Variance: prevent collapse (each dim must vary across batch) ---
    def variance_term(z):
        std = torch.sqrt(z.var(dim=0) + 1e-4)  # std per dimension
        return torch.mean(F.relu(1.0 - std))    # hinge: penalize if std < 1

    var_loss = variance_term(z1) + variance_term(z2)

    # --- Covariance: decorrelate dimensions ---
    def covariance_term(z):
        z_centered = z - z.mean(dim=0)
        cov = (z_centered.T @ z_centered) / (batch_size - 1)  # (dim, dim)
        # Zero out diagonal — we only penalize off-diagonal
        off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        return off_diag / dim

    cov_loss = covariance_term(z1) + covariance_term(z2)

    total = nu_inv * inv_loss + lam_var * var_loss + mu_cov * cov_loss
    return total, inv_loss.item(), var_loss.item(), cov_loss.item()


# ---------------------------------------------------------------------------
# Ranking Loss
# ---------------------------------------------------------------------------

def ranking_loss(val_far, val_closer, margin=1.0):
    """
    Margin ranking loss: h(far_state) should be larger than h(closer_state).
    loss = max(0, margin - (h_far - h_closer))

    For A*, we need h(far) > h(closer). This loss directly optimizes
    the ordering that A* relies on.
    """
    return F.margin_ranking_loss(
        val_far, val_closer,
        target=torch.ones_like(val_far),  # val_far should be > val_closer
        margin=margin,
    )


# ---------------------------------------------------------------------------
# Data Generation
# ---------------------------------------------------------------------------

def generate_batch(batch_size, max_depth=15, rng=None):
    """
    Generate training data from scramble trajectories.

    Returns:
        far_oh:     (batch, 324) — states farther from solved
        closer_oh:  (batch, 324) — states one step closer
        far_depth:  (batch,) — scramble depth of far state (noisy label)
        closer_depth: (batch,) — scramble depth of closer state
    """
    if rng is None:
        rng = np.random.RandomState()

    far_states, closer_states = [], []
    far_depths, closer_depths = [], []

    for _ in range(batch_size):
        depth = rng.randint(1, max_depth + 1)
        state = SOLVED.copy()
        trajectory = [state.copy()]

        for _ in range(depth):
            move = rng.randint(0, NUM_MOVES)
            state = apply_move(state, move)
            trajectory.append(state.copy())

        # Pick a random pair from the trajectory
        idx = rng.randint(1, len(trajectory))
        far_states.append(state_to_onehot(trajectory[idx]))
        closer_states.append(state_to_onehot(trajectory[idx - 1]))
        far_depths.append(idx)
        closer_depths.append(idx - 1)

    return (
        np.array(far_states, dtype=np.float32),
        np.array(closer_states, dtype=np.float32),
        np.array(far_depths, dtype=np.float32),
        np.array(closer_depths, dtype=np.float32),
    )


def generate_multi_pair_batch(batch_size, max_depth=15, rng=None):
    """
    Generate ranking pairs with VARIABLE gaps, not just one-step.
    For each trajectory, sample two points (i, j) where i > j.
    Larger gaps give stronger ranking signal.
    """
    if rng is None:
        rng = np.random.RandomState()

    far_states, closer_states = [], []
    far_depths, closer_depths = [], []

    for _ in range(batch_size):
        depth = rng.randint(2, max_depth + 1)
        state = SOLVED.copy()
        trajectory = [state.copy()]

        for _ in range(depth):
            move = rng.randint(0, NUM_MOVES)
            state = apply_move(state, move)
            trajectory.append(state.copy())

        # Pick two distinct points: i > j
        i = rng.randint(1, len(trajectory))
        j = rng.randint(0, i)

        far_states.append(state_to_onehot(trajectory[i]))
        closer_states.append(state_to_onehot(trajectory[j]))
        far_depths.append(i)
        closer_depths.append(j)

    return (
        np.array(far_states, dtype=np.float32),
        np.array(closer_states, dtype=np.float32),
        np.array(far_depths, dtype=np.float32),
        np.array(closer_depths, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_greedy(encoder, depth, n_trials=30, max_steps=50, rng=None, device='cpu'):
    """
    Greedy solve using scalar heuristic.
    Pick the neighbor with LOWEST h-value (closest to solved).
    """
    if rng is None:
        rng = np.random.RandomState(42)

    solved = 0
    for _ in range(n_trials):
        state, _ = scramble(depth, rng)
        for step in range(max_steps):
            if is_solved(state):
                solved += 1
                break
            nbrs = get_neighbors(state)
            nbr_oh = torch.tensor(
                np.array([state_to_onehot(n) for n in nbrs]),
                dtype=torch.float32, device=device
            )
            h_vals = encoder.heuristic(nbr_oh)
            best = h_vals.argmin().item()  # lowest h = closest to solved
            state = nbrs[best]
        else:
            if is_solved(state):
                solved += 1
    return solved, n_trials


@torch.no_grad()
def eval_astar(encoder, depth, n_trials=30, max_nodes=10000, rng=None, device='cpu'):
    """A* search using scalar heuristic h(state)."""
    import heapq
    if rng is None:
        rng = np.random.RandomState(42)

    solved = 0
    total_expanded = 0

    for _ in range(n_trials):
        state, _ = scramble(depth, rng)
        if is_solved(state):
            solved += 1
            continue

        counter = 0
        visited = {state.tobytes()}
        oh = torch.tensor(state_to_onehot(state), dtype=torch.float32, device=device).unsqueeze(0)
        h0 = encoder.heuristic(oh).item()
        heap = [(h0, counter, 0, state)]
        expanded = 0
        found = False

        while heap and expanded < max_nodes:
            f, _, g, cur = heapq.heappop(heap)
            expanded += 1
            nbrs = get_neighbors(cur)
            new_nbrs = []

            for n in nbrs:
                k = n.tobytes()
                if k not in visited:
                    visited.add(k)
                    if is_solved(n):
                        found = True
                        break
                    new_nbrs.append(n)

            if found:
                solved += 1
                total_expanded += expanded
                break

            if new_nbrs:
                nbr_oh = torch.tensor(
                    np.array([state_to_onehot(n) for n in new_nbrs]),
                    dtype=torch.float32, device=device
                )
                h_vals = encoder.heuristic(nbr_oh).cpu().numpy()
                for n, h in zip(new_nbrs, h_vals):
                    counter += 1
                    heapq.heappush(heap, (g + 1 + float(h), counter, g + 1, n))
        else:
            total_expanded += expanded

    return solved, n_trials, total_expanded


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--steps', type=int, default=200_000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--max_depth', type=int, default=15)
    parser.add_argument('--margin', type=float, default=1.0,
                        help='Margin for ranking loss')
    parser.add_argument('--lam_rank', type=float, default=1.0,
                        help='Weight for ranking loss')
    parser.add_argument('--lam_vic', type=float, default=0.1,
                        help='Weight for VICReg loss')
    parser.add_argument('--lam_reg', type=float, default=0.01,
                        help='Weight for soft regression loss (noisy depth labels)')
    parser.add_argument('--eval_every', type=int, default=5000)
    parser.add_argument('--outdir', type=str, default='jepa_rank_results')
    args = parser.parse_args()

    if args.device is None:
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        dev = torch.device(args.device)
    print(f'Device: {dev}')

    os.makedirs(args.outdir, exist_ok=True)
    log_file = open(os.path.join(args.outdir, 'log.txt'), 'w')

    def log(msg):
        print(msg)
        log_file.write(msg + '\n')
        log_file.flush()

    # Model
    encoder = RankEncoder(embed_dim=64).to(dev)

    n_params = sum(p.numel() for p in encoder.parameters())
    log(f'Encoder params: {n_params:,}  (includes 54 gates + value head)')
    log(f'Ranking margin: {args.margin}')
    log(f'Loss weights: rank={args.lam_rank} vicreg={args.lam_vic} regression={args.lam_reg}')
    log(f'Training steps: {args.steps:,}')
    log('')

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    rng = np.random.RandomState(42)
    best_solve_d5 = -1
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # Alternate between single-step and multi-gap pairs
        if step % 2 == 0:
            far_np, closer_np, far_d, closer_d = generate_multi_pair_batch(
                args.batch, max_depth=args.max_depth, rng=rng
            )
        else:
            far_np, closer_np, far_d, closer_d = generate_batch(
                args.batch, max_depth=args.max_depth, rng=rng
            )

        far_t = torch.tensor(far_np, device=dev)
        closer_t = torch.tensor(closer_np, device=dev)
        far_depth_t = torch.tensor(far_d, device=dev)
        closer_depth_t = torch.tensor(closer_d, device=dev)

        # Forward
        emb_far, val_far = encoder(far_t)
        emb_closer, val_closer = encoder(closer_t)

        # === Loss 1: Ranking ===
        # h(far) should be > h(closer) by at least `margin`
        loss_rank = ranking_loss(val_far, val_closer, margin=args.margin)

        # === Loss 2: VICReg on embeddings ===
        loss_vic, inv_l, var_l, cov_l = vicreg_loss(emb_far, emb_closer)

        # === Loss 3: Soft regression (optional stabilizer) ===
        # Noisy signal: h(state) ≈ scramble_depth
        # Low weight — just helps with scale, ranking does the real work
        loss_reg = F.smooth_l1_loss(val_far, far_depth_t) + \
                   F.smooth_l1_loss(val_closer, closer_depth_t)

        # Combined
        loss = (args.lam_rank * loss_rank +
                args.lam_vic * loss_vic +
                args.lam_reg * loss_reg)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Logging
        if step % 1000 == 0:
            elapsed = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            log(f'Step {step:>7d} | Loss {loss.item():.4f} '
                f'(rank={loss_rank.item():.4f} vic={loss_vic.item():.4f} reg={loss_reg.item():.4f}) '
                f'| h_far={val_far.mean().item():.2f} h_close={val_closer.mean().item():.2f} '
                f'| LR {lr:.2e} | {elapsed:.0f}s')

        # Evaluation
        if step % args.eval_every == 0:
            encoder.eval()
            log(f'\n--- Eval at step {step} ---')

            # Gate values
            gates = encoder.get_gate_values()
            log(f'Gates: min={gates.min():.3f} max={gates.max():.3f} '
                f'mean={gates.mean():.3f} std={gates.std():.3f}')

            # Greedy solve rates
            for d in [3, 5, 7]:
                s, n = eval_greedy(encoder, d, n_trials=30,
                                   device=dev, rng=np.random.RandomState(999))
                log(f'  Greedy  d={d}: {s}/{n} ({s/n*100:.0f}%)')

            # A* solve rates (small budget for speed)
            for d in [5, 7]:
                s, n, exp = eval_astar(encoder, d, n_trials=30, max_nodes=10000,
                                       device=dev, rng=np.random.RandomState(999))
                log(f'  A*10K   d={d}: {s}/{n} ({s/n*100:.0f}%)  expanded={exp}')

            # Track best by d=5 greedy
            s5, _ = eval_greedy(encoder, 5, n_trials=30,
                                device=dev, rng=np.random.RandomState(999))
            if s5 > best_solve_d5:
                best_solve_d5 = s5
                torch.save({
                    'encoder': encoder.state_dict(),
                    'step': step,
                    'loss': loss.item(),
                    'gates': gates,
                    'solve_d5': s5,
                }, os.path.join(args.outdir, 'best.pt'))
                log(f'  ** New best: d5={s5}/30 **')

            log('')
            encoder.train()

    # Final save
    gates = encoder.get_gate_values()
    torch.save({
        'encoder': encoder.state_dict(),
        'step': args.steps,
        'loss': loss.item(),
        'gates': gates,
    }, os.path.join(args.outdir, 'final.pt'))
    np.save(os.path.join(args.outdir, 'gate_values.npy'), gates)

    # Final full eval
    encoder.eval()
    log('\n' + '=' * 60)
    log('FINAL EVALUATION')
    log('=' * 60)

    for d in [3, 5, 7, 8]:
        s, n = eval_greedy(encoder, d, n_trials=30,
                           device=dev, rng=np.random.RandomState(777))
        log(f'  Greedy  d={d}: {s}/{n} ({s / n * 100:.0f}%)')

    for d in [5, 7, 8]:
        s, n, exp = eval_astar(encoder, d, n_trials=30, max_nodes=50000,
                               device=dev, rng=np.random.RandomState(777))
        log(f'  A*50K   d={d}: {s}/{n} ({s / n * 100:.0f}%)  expanded={exp}')

    # Gate analysis
    log('\n' + '=' * 60)
    log('STICKER GATE ANALYSIS')
    log('=' * 60)
    face_names = ['Up (White)', 'Down (Yellow)', 'Front (Red)',
                  'Back (Orange)', 'Left (Blue)', 'Right (Green)']
    for face_idx, face_name in enumerate(face_names):
        start = face_idx * 9
        face_gates = gates[start:start + 9]
        log(f'  {face_name:>16s}:')
        for row in range(3):
            cells = [f'{face_gates[row * 3 + c]:.2f}' for c in range(3)]
            log(f'                    {" ".join(cells)}')
        log('')

    log(f'Most attended:  {np.argsort(gates)[-8:][::-1]}')
    log(f'Most ignored:   {np.argsort(gates)[:8]}')

    # Value calibration check
    log('\n' + '=' * 60)
    log('VALUE CALIBRATION')
    log('=' * 60)
    log('Expected: h increases with scramble depth')
    for d in [0, 1, 3, 5, 7, 10, 15]:
        vals = []
        for _ in range(50):
            if d == 0:
                state = SOLVED.copy()
            else:
                state, _ = scramble(d, np.random.RandomState())
            oh = torch.tensor(state_to_onehot(state),
                              dtype=torch.float32, device=dev).unsqueeze(0)
            vals.append(encoder.heuristic(oh).item())
        log(f'  d={d:>2}: h = {np.mean(vals):.3f} ± {np.std(vals):.3f}')

    log_file.close()
    print('\nDone.')


if __name__ == '__main__':
    main()
