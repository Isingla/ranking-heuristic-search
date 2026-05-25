"""
JEPA Rank v4 — 10M params, targeting God's Number (d=20)
=========================================================
Changes from v3:
  1. Encoder: 324->2048->1024->512->256 (4 layers, much wider)
  2. Value head: 256->512->256->1 (deeper)
  3. max_depth=30 (well past God's Number)
  4. Curriculum training: depth 1-10 first, expand every 100K steps
  5. 600K total steps
  ~10M params

Usage:
    python jepa_rank_v4.py          # overnight on 4090, ~3-4 hours
"""

import sys,os,time,argparse,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,heapq
sys.path.insert(0,'/workspace/moonshot_v2')
from cube_env import MOVE_PERMS,apply_move,SOLVED,NUM_MOVES,scramble,state_to_onehot,is_solved,get_neighbors

class RankEncoderV4(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        self.sticker_gates = nn.Parameter(torch.zeros(54))
        self.backbone = nn.Sequential(
            nn.Linear(324, 3072), nn.LayerNorm(3072), nn.GELU(),
            nn.Linear(3072, 1536), nn.LayerNorm(1536), nn.GELU(),
            nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = x.view(-1, 54, 6)
        g = torch.sigmoid(self.sticker_gates).unsqueeze(0).unsqueeze(-1)
        x = x * g
        x = x.view(-1, 324)
        emb = self.backbone(x)
        val = self.value_head(emb).squeeze(-1)
        return emb, val

    def heuristic(self, x):
        _, v = self.forward(x)
        return v

    def get_gate_values(self):
        with torch.no_grad():
            return torch.sigmoid(self.sticker_gates).cpu().numpy()


def vicreg_loss(z1, z2, lam_var=25.0, mu_cov=1.0, nu_inv=25.0):
    batch_size, dim = z1.shape
    inv_loss = F.mse_loss(z1, z2)
    def variance_term(z):
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return torch.mean(F.relu(1.0 - std))
    var_loss = variance_term(z1) + variance_term(z2)
    def covariance_term(z):
        zc = z - z.mean(dim=0)
        cov = (zc.T @ zc) / (batch_size - 1)
        off = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        return off / dim
    cov_loss = covariance_term(z1) + covariance_term(z2)
    total = nu_inv * inv_loss + lam_var * var_loss + mu_cov * cov_loss
    return total, inv_loss.item(), var_loss.item(), cov_loss.item()


def ranking_loss(val_far, val_closer, margin=1.0):
    return F.margin_ranking_loss(val_far, val_closer,
                                  target=torch.ones_like(val_far), margin=margin)


def get_curriculum_depth(step, total_steps):
    """
    Curriculum schedule:
      Steps 0-100K:     depth 1-10  (nail the fundamentals)
      Steps 100K-200K:  depth 1-15  (extend range)
      Steps 200K-350K:  depth 1-20  (target God's Number)
      Steps 350K-500K:  depth 1-25  (push past)
      Steps 500K-600K:  depth 1-30  (full distribution)
    """
    if step < 100_000:
        return 10
    elif step < 200_000:
        return 15
    elif step < 350_000:
        return 20
    elif step < 500_000:
        return 25
    else:
        return 30


def generate_batch(batch_size, max_depth=20, rng=None):
    if rng is None:
        rng = np.random.RandomState()
    far_s, closer_s, far_d, closer_d = [], [], [], []
    for _ in range(batch_size):
        depth = rng.randint(1, max_depth + 1)
        state = SOLVED.copy()
        traj = [state.copy()]
        for _ in range(depth):
            move = rng.randint(0, NUM_MOVES)
            state = apply_move(state, move)
            traj.append(state.copy())
        idx = rng.randint(1, len(traj))
        far_s.append(state_to_onehot(traj[idx]))
        closer_s.append(state_to_onehot(traj[idx - 1]))
        far_d.append(idx)
        closer_d.append(idx - 1)
    return (np.array(far_s, dtype=np.float32), np.array(closer_s, dtype=np.float32),
            np.array(far_d, dtype=np.float32), np.array(closer_d, dtype=np.float32))


def generate_multi_pair_batch(batch_size, max_depth=20, rng=None):
    if rng is None:
        rng = np.random.RandomState()
    far_s, closer_s, far_d, closer_d = [], [], [], []
    for _ in range(batch_size):
        depth = rng.randint(2, max_depth + 1)
        state = SOLVED.copy()
        traj = [state.copy()]
        for _ in range(depth):
            move = rng.randint(0, NUM_MOVES)
            state = apply_move(state, move)
            traj.append(state.copy())
        i = rng.randint(1, len(traj))
        j = rng.randint(0, i)
        far_s.append(state_to_onehot(traj[i]))
        closer_s.append(state_to_onehot(traj[j]))
        far_d.append(i)
        closer_d.append(j)
    return (np.array(far_s, dtype=np.float32), np.array(closer_s, dtype=np.float32),
            np.array(far_d, dtype=np.float32), np.array(closer_d, dtype=np.float32))


@torch.no_grad()
def eval_greedy(encoder, depth, n_trials=30, max_steps=60, rng=None, device='cpu'):
    if rng is None:
        rng = np.random.RandomState(42)
    solved = 0
    for _ in range(n_trials):
        state, _ = scramble(depth, rng)
        for step in range(max_steps):
            if is_solved(state):
                solved += 1; break
            nbrs = get_neighbors(state)
            nbr_oh = torch.tensor(np.array([state_to_onehot(n) for n in nbrs]),
                                  dtype=torch.float32, device=device)
            h = encoder.heuristic(nbr_oh)
            state = nbrs[h.argmin().item()]
        else:
            if is_solved(state): solved += 1
    return solved, n_trials


@torch.no_grad()
def eval_astar(encoder, depth, n_trials=30, max_nodes=10000, rng=None, device='cpu'):
    if rng is None:
        rng = np.random.RandomState(42)
    solved = 0; total_exp = 0
    for _ in range(n_trials):
        state, _ = scramble(depth, rng)
        if is_solved(state):
            solved += 1; continue
        counter = 0; visited = {state.tobytes()}
        oh = torch.tensor(state_to_onehot(state), dtype=torch.float32, device=device).unsqueeze(0)
        h0 = encoder.heuristic(oh).item()
        heap = [(h0, counter, 0, state)]; expanded = 0; found = False
        while heap and expanded < max_nodes:
            f, _, g, cur = heapq.heappop(heap); expanded += 1
            nbrs = get_neighbors(cur); new = []
            for n in nbrs:
                k = n.tobytes()
                if k not in visited:
                    visited.add(k)
                    if is_solved(n):
                        found = True; break
                    new.append(n)
            if found:
                solved += 1; total_exp += expanded; break
            if new:
                no = torch.tensor(np.array([state_to_onehot(n) for n in new]),
                                  dtype=torch.float32, device=device)
                hv = encoder.heuristic(no).cpu().numpy()
                for n, h in zip(new, hv):
                    counter += 1
                    heapq.heappush(heap, (g + 1 + float(h), counter, g + 1, n))
        else:
            total_exp += expanded
    return solved, n_trials, total_exp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--steps', type=int, default=600_000)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--lam_rank', type=float, default=1.0)
    parser.add_argument('--lam_vic', type=float, default=0.1)
    parser.add_argument('--lam_reg', type=float, default=0.01)
    parser.add_argument('--eval_every', type=int, default=50000)
    parser.add_argument('--outdir', type=str, default='jepa_rank_v4_results')
    args = parser.parse_args()

    if args.device is None:
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        dev = torch.device(args.device)
    print(f'Device: {dev}')

    os.makedirs(args.outdir, exist_ok=True)
    log_file = open(os.path.join(args.outdir, 'log.txt'), 'w')

    def log(msg):
        print(msg); log_file.write(msg + '\n'); log_file.flush()

    encoder = RankEncoderV4(embed_dim=256).to(dev)
    n_params = sum(p.numel() for p in encoder.parameters())
    log(f'Encoder params: {n_params:,}')
    log(f'Architecture: 324->2048->1024->512->256 embed, 256->512->256->1 value head')
    log(f'Curriculum: d=10(0-100K) -> d=15(100-200K) -> d=20(200-350K) -> d=25(350-500K) -> d=30(500-600K)')
    log(f'Training steps: {args.steps:,}')
    log(f'Batch size: {args.batch}')
    log('')

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    rng = np.random.RandomState(42)
    best_solve = 0
    t0 = time.time()
    prev_max_depth = 0

    for step in range(1, args.steps + 1):
        cur_max_depth = get_curriculum_depth(step, args.steps)

        # Log curriculum transitions
        if cur_max_depth != prev_max_depth:
            log(f'\n>>> Curriculum shift at step {step}: max_depth = {cur_max_depth} <<<\n')
            prev_max_depth = cur_max_depth

        if step % 2 == 0:
            far_np, closer_np, far_d, closer_d = generate_multi_pair_batch(
                args.batch, max_depth=cur_max_depth, rng=rng)
        else:
            far_np, closer_np, far_d, closer_d = generate_batch(
                args.batch, max_depth=cur_max_depth, rng=rng)

        far_t = torch.tensor(far_np, device=dev)
        closer_t = torch.tensor(closer_np, device=dev)
        far_dt = torch.tensor(far_d, device=dev)
        closer_dt = torch.tensor(closer_d, device=dev)

        emb_far, val_far = encoder(far_t)
        emb_closer, val_closer = encoder(closer_t)

        loss_rank = ranking_loss(val_far, val_closer, margin=args.margin)
        loss_vic, inv_l, var_l, cov_l = vicreg_loss(emb_far, emb_closer)
        loss_reg = F.smooth_l1_loss(val_far, far_dt) + F.smooth_l1_loss(val_closer, closer_dt)
        loss = args.lam_rank * loss_rank + args.lam_vic * loss_vic + args.lam_reg * loss_reg

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 5000 == 0:
            elapsed = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            log(f'Step {step:>7d} | Loss {loss.item():.4f} '
                f'(rank={loss_rank.item():.4f} vic={loss_vic.item():.4f} reg={loss_reg.item():.4f}) '
                f'| h_far={val_far.mean().item():.2f} h_close={val_closer.mean().item():.2f} '
                f'| depth={cur_max_depth} | LR {lr:.2e} | {elapsed:.0f}s')

        if step % args.eval_every == 0:
            encoder.eval()
            log(f'\n--- Eval at step {step} (curriculum depth={cur_max_depth}) ---')

            gates = encoder.get_gate_values()
            log(f'Gates: min={gates.min():.3f} max={gates.max():.3f} '
                f'mean={gates.mean():.3f} std={gates.std():.3f}')

            for d in [5, 7, 10, 15, 20]:
                s, n = eval_greedy(encoder, d, n_trials=30, device=dev,
                                   rng=np.random.RandomState(999))
                log(f'  Greedy  d={d:>2}: {s}/{n} ({s/n*100:.0f}%)')

            for d in [10]:
                s, n, exp = eval_astar(encoder, d, n_trials=30, max_nodes=50000,
                                       device=dev, rng=np.random.RandomState(999))
                log(f'  A*50K   d={d:>2}: {s}/{n} ({s/n*100:.0f}%)  expanded={exp}')

            # Save best based on d=15 + d=20 A* combined
            s15, _, _ = eval_astar(encoder, 15, n_trials=30, max_nodes=50000,
                                   device=dev, rng=np.random.RandomState(999))
            s20, _, _ = eval_astar(encoder, 20, n_trials=30, max_nodes=50000,
                                   device=dev, rng=np.random.RandomState(999))
            combined = s15 + s20
            if combined > best_solve:
                best_solve = combined
                torch.save({
                    'encoder': encoder.state_dict(),
                    'step': step,
                    'loss': loss.item(),
                    'gates': gates,
                    'best_solve_d15': s15,
                    'best_solve_d20': s20,
                }, os.path.join(args.outdir, 'best.pt'))
                log(f'  ** New best: d15={s15}/30 + d20={s20}/30 = {combined}/60 **')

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

    # FINAL EVALUATION — comprehensive
    encoder.eval()
    log('\n' + '=' * 60)
    log('FINAL EVALUATION — v4 (10M params, curriculum)')
    log('=' * 60)

    for d in [3, 5, 7, 8, 10, 12, 15, 17, 20]:
        s, n = eval_greedy(encoder, d, n_trials=30, device=dev,
                           rng=np.random.RandomState(777))
        log(f'  Greedy  d={d:>2}: {s}/{n} ({s/n*100:.0f}%)')

    for d in [5, 7, 8, 10, 12, 15, 17, 20]:
        s, n, exp = eval_astar(encoder, d, n_trials=30, max_nodes=1_000_000,
                               device=dev, rng=np.random.RandomState(777))
        log(f'  A*1M    d={d:>2}: {s}/{n} ({s/n*100:.0f}%)  avg_expanded={exp // max(n, 1)}')

    # Value calibration
    log('\n' + '=' * 60)
    log('VALUE CALIBRATION')
    log('=' * 60)
    for d in [0, 1, 3, 5, 7, 10, 12, 15, 17, 20, 25, 30]:
        vals = []
        for _ in range(100):
            if d == 0:
                state = SOLVED.copy()
            else:
                state, _ = scramble(d, np.random.RandomState())
            oh = torch.tensor(state_to_onehot(state),
                              dtype=torch.float32, device=dev).unsqueeze(0)
            vals.append(encoder.heuristic(oh).item())
        log(f'  d={d:>2}: h = {np.mean(vals):.3f} +/- {np.std(vals):.3f}')

    # Sticker gates
    log('\nSTICKER GATES:')
    face_names = ['Up', 'Down', 'Front', 'Back', 'Left', 'Right']
    for fi, fn in enumerate(face_names):
        fg = gates[fi * 9:(fi + 1) * 9]
        for row in range(3):
            cells = [f'{fg[row * 3 + c]:.2f}' for c in range(3)]
            log(f'  {fn if row == 1 else "":>6s}  {" ".join(cells)}')

    log_file.close()
    print('\nDone.')


if __name__ == '__main__':
    main()
