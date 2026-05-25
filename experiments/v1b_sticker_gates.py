"""
JEPA Rubik's Cube Trainer — Gated Sticker Encoder (v1)
======================================================
Drop into /workspace on your pod alongside cube_env.py and run:
    python jepa_gated_v1.py              # auto-detects GPU or CPU
    python jepa_gated_v1.py --device cpu  # force CPU (~3-4 hrs for 200K steps)
    python jepa_gated_v1.py --device cuda # force GPU (~20 min)

What's new vs. your prior training:
  1. Learned sticker gates — 54 sigmoid-gated scalars that learn per-sticker
     importance BEFORE the MLP sees anything. After training, inspect which
     stickers the network cares about.
  2. Explicit EMA target encoder — confirmed JEPA asymmetry. Target encoder
     weights never see gradients, only slow-track the online encoder.
  3. Same Enc/Pred architecture so you can compare apples-to-apples.

Outputs:  jepa_gated_results/
  - best.pt          (lowest val loss checkpoint)
  - final.pt         (end-of-training checkpoint)
  - gate_values.npy  (54 learned gate importances, 0-1)
  - log.txt          (training log)
"""

import sys, os, time, argparse, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/workspace/moonshot_v2')
from cube_env import scramble, state_to_onehot, is_solved, get_neighbors

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

class GatedEncoder(nn.Module):
    """MLP encoder with 54 learned sticker gates."""
    def __init__(self, embed_dim=64):
        super().__init__()
        # 54 gate parameters — one per sticker
        self.sticker_gates = nn.Parameter(torch.zeros(54))

        self.net = nn.Sequential(
            nn.Linear(324, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x):
        # x: (batch, 324)
        x = x.view(-1, 54, 6)                                # (batch, 54, 6)
        g = torch.sigmoid(self.sticker_gates).unsqueeze(0).unsqueeze(-1)  # (1, 54, 1)
        x = x * g                                             # gate each sticker
        x = x.view(-1, 324)                                   # flatten back
        return self.net(x)

    def get_gate_values(self):
        """Return numpy array of 54 gate importances in [0, 1]."""
        with torch.no_grad():
            return torch.sigmoid(self.sticker_gates).cpu().numpy()


class Predictor(nn.Module):
    """Predicts 'one step closer' in embedding space."""
    def __init__(self, embed_dim=64, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# EMA target encoder
# ---------------------------------------------------------------------------

@torch.no_grad()
def ema_update(online: nn.Module, target: nn.Module, tau: float = 0.996):
    """Exponential moving average: target = tau*target + (1-tau)*online."""
    for p_o, p_t in zip(online.parameters(), target.parameters()):
        p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_batch(batch_size: int, max_depth: int = 15, rng=None):
    """
    Generate (current_state, closer_state) pairs.
    Returns two numpy arrays of one-hot encodings, shape (batch_size, 324).
    """
    if rng is None:
        rng = np.random.RandomState()

    currents = []
    closers = []

    for _ in range(batch_size):
        depth = rng.randint(1, max_depth + 1)
        # Scramble: get the full trajectory
        # scramble() returns (final_state, move_list)
        # We need intermediate states, so we rebuild the trajectory
        from cube_env import MOVE_PERMS, apply_move, SOLVED, NUM_MOVES
        state = SOLVED.copy()
        trajectory = [state.copy()]
        for _ in range(depth):
            move = rng.randint(0, NUM_MOVES)
            state = apply_move(state, move)
            trajectory.append(state.copy())

        # Pick a random point in the trajectory (not the solved state)
        idx = rng.randint(1, len(trajectory))
        current = trajectory[idx]
        closer = trajectory[idx - 1]

        currents.append(state_to_onehot(current))
        closers.append(state_to_onehot(closer))

    return np.array(currents, dtype=np.float32), np.array(closers, dtype=np.float32)


# ---------------------------------------------------------------------------
# Evaluation: greedy solve rate
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_greedy(online_enc, predictor, depth, n_trials=30, max_steps=50, rng=None, device='cpu'):
    """Greedy solve: always pick the neighbor closest to predicted-closer."""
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
            cur_oh = torch.tensor(state_to_onehot(state), dtype=torch.float32, device=device).unsqueeze(0)
            nbr_oh = torch.tensor(
                np.array([state_to_onehot(n) for n in nbrs]), dtype=torch.float32, device=device
            )
            cur_code = online_enc(cur_oh)
            pred_closer = predictor(cur_code)
            nbr_codes = online_enc(nbr_oh)
            dists = (nbr_codes - pred_closer).pow(2).sum(-1)
            best = dists.argmin().item()
            state = nbrs[best]
        else:
            if is_solved(state):
                solved += 1
    return solved, n_trials


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--steps', type=int, default=200_000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--tau', type=float, default=0.996, help='EMA decay for target encoder')
    parser.add_argument('--max_depth', type=int, default=15)
    parser.add_argument('--eval_every', type=int, default=5000)
    parser.add_argument('--outdir', type=str, default='jepa_gated_results')
    args = parser.parse_args()

    # Device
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

    # Models
    online_enc = GatedEncoder(embed_dim=64).to(dev)
    target_enc = copy.deepcopy(online_enc).to(dev)
    predictor = Predictor(embed_dim=64, hidden=256).to(dev)

    # Target encoder does NOT get gradients
    for p in target_enc.parameters():
        p.requires_grad = False

    # Count params
    n_online = sum(p.numel() for p in online_enc.parameters())
    n_pred = sum(p.numel() for p in predictor.parameters())
    log(f'Online encoder params: {n_online:,}  (includes 54 gate params)')
    log(f'Predictor params:      {n_pred:,}')
    log(f'Total trainable:       {n_online + n_pred:,}')
    log(f'EMA tau:               {args.tau}')
    log(f'Max scramble depth:    {args.max_depth}')
    log(f'Training steps:        {args.steps:,}')
    log('')

    # Optimizer — trains online_enc + predictor, NOT target_enc
    optimizer = torch.optim.AdamW(
        list(online_enc.parameters()) + list(predictor.parameters()),
        lr=args.lr, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    rng = np.random.RandomState(42)
    eval_rng = np.random.RandomState(999)
    best_loss = float('inf')
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # Generate batch
        cur_np, closer_np = generate_batch(args.batch, max_depth=args.max_depth, rng=rng)
        cur_t = torch.tensor(cur_np, device=dev)
        closer_t = torch.tensor(closer_np, device=dev)

        # Forward
        online_code = online_enc(cur_t)           # online encoder on current state
        predicted = predictor(online_code)         # predict what closer looks like

        with torch.no_grad():
            target_code = target_enc(closer_t)     # EMA target encoder on closer state

        # Loss: MSE between prediction and target
        loss = F.mse_loss(predicted, target_code)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(online_enc.parameters()) + list(predictor.parameters()), 1.0
        )
        optimizer.step()
        scheduler.step()

        # EMA update target encoder
        ema_update(online_enc, target_enc, tau=args.tau)

        # Logging
        if step % 1000 == 0:
            elapsed = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            log(f'Step {step:>7d} | Loss {loss.item():.5f} | LR {lr:.2e} | {elapsed:.0f}s')

        # Evaluation
        if step % args.eval_every == 0:
            online_enc.eval()
            predictor.eval()

            log(f'\n--- Eval at step {step} ---')

            # Gate values
            gates = online_enc.get_gate_values()
            top5 = np.argsort(gates)[-5:][::-1]
            bot5 = np.argsort(gates)[:5]
            log(f'Gate stats: min={gates.min():.3f} max={gates.max():.3f} mean={gates.mean():.3f} std={gates.std():.3f}')
            log(f'Top 5 stickers: {top5} values: {gates[top5]}')
            log(f'Bot 5 stickers: {bot5} values: {gates[bot5]}')

            # Greedy solve rates
            for d in [3, 5, 7]:
                s, n = eval_greedy(online_enc, predictor, d, n_trials=30, device=dev, rng=np.random.RandomState(999))
                log(f'  d={d}: {s}/{n} ({s/n*100:.0f}%)')

            log('')

            # Save best
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save({
                    'online_encoder': online_enc.state_dict(),
                    'target_encoder': target_enc.state_dict(),
                    'predictor': predictor.state_dict(),
                    'step': step,
                    'loss': loss.item(),
                    'gates': gates,
                }, os.path.join(args.outdir, 'best.pt'))
                log(f'  Saved best (loss={best_loss:.5f})')

            online_enc.train()
            predictor.train()

    # Final save
    gates = online_enc.get_gate_values()
    torch.save({
        'online_encoder': online_enc.state_dict(),
        'target_encoder': target_enc.state_dict(),
        'predictor': predictor.state_dict(),
        'step': args.steps,
        'loss': loss.item(),
        'gates': gates,
    }, os.path.join(args.outdir, 'final.pt'))
    np.save(os.path.join(args.outdir, 'gate_values.npy'), gates)

    log(f'\nTraining complete. Final loss: {loss.item():.5f}')
    log(f'Gate values saved to {args.outdir}/gate_values.npy')

    # Print final gate analysis
    log('\n' + '='*60)
    log('STICKER GATE ANALYSIS')
    log('='*60)
    log('Sticker importance (0=ignored, 1=fully used):')
    log('')

    # Group by face (9 stickers per face)
    face_names = ['Up (White)', 'Down (Yellow)', 'Front (Red)', 'Back (Orange)', 'Left (Blue)', 'Right (Green)']
    for face_idx, face_name in enumerate(face_names):
        start = face_idx * 9
        face_gates = gates[start:start+9]
        bar = ' '.join([f'{v:.2f}' for v in face_gates])
        log(f'  {face_name:>16s}: [{bar}]')
        # Show as 3x3 grid
        for row in range(3):
            cells = [f'{face_gates[row*3+c]:.2f}' for c in range(3)]
            log(f'                    {" ".join(cells)}')
        log('')

    log(f'Most attended stickers:  {np.argsort(gates)[-8:][::-1]}')
    log(f'Most ignored stickers:   {np.argsort(gates)[:8]}')

    log_file.close()
    print('Done.')


if __name__ == '__main__':
    main()
