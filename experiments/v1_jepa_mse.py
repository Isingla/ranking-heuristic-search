import sys, os, time, heapq, json, copy
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, "/workspace/moonshot_v2")
from cube_env import scramble, state_to_onehot, is_solved, get_neighbors, SOLVED, apply_move

INPUT_DIM = 324
NUM_MOVES = 18

def generate_trajectory(max_depth, rng):
    trajectory = [SOLVED.copy()]
    state = SOLVED.copy()
    for _ in range(max_depth):
        move = rng.randint(0, NUM_MOVES)
        state = apply_move(state, move)
        trajectory.append(state.copy())
    return trajectory

class Encoder(nn.Module):
    def __init__(self, rep_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, rep_dim))
    def forward(self, x): return self.net(x)

class Predictor(nn.Module):
    def __init__(self, rep_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(rep_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, rep_dim))
    def forward(self, x): return self.net(x)

class JEPAPlanner(nn.Module):
    def __init__(self, rep_dim=64, ema_decay=0.996):
        super().__init__()
        self.online_encoder = Encoder(rep_dim)
        self.predictor = Predictor(rep_dim)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for p in self.target_encoder.parameters(): p.requires_grad = False
        self.ema_decay = ema_decay
    @torch.no_grad()
    def update_target(self):
        for op, tp in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            tp.data = self.ema_decay * tp.data + (1 - self.ema_decay) * op.data
    def forward(self, current_oh, closer_oh):
        online_rep = self.online_encoder(current_oh)
        prediction = self.predictor(online_rep)
        with torch.no_grad():
            target_rep = self.target_encoder(closer_oh)
        return prediction, target_rep, online_rep
    def encode(self, state_oh):
        return self.online_encoder(state_oh)

def variance_loss(reps, min_std=0.5):
    return F.relu(min_std - reps.std(dim=0)).mean()

def covariance_loss(reps):
    B, D = reps.shape
    c = reps - reps.mean(0)
    cov = (c.T @ c) / max(B-1, 1)
    mask = ~torch.eye(D, device=reps.device, dtype=torch.bool)
    return cov[mask].pow(2).mean()

def main():
    os.makedirs("jepa_planning_results", exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")

    REP_DIM = 64
    MAX_SCRAMBLE = 20
    BATCH_SIZE = 1024
    TRAJ_PER_BATCH = 100
    TOTAL_STEPS = 200000
    LR = 3e-4
    VAR_COEFF = 0.1
    COV_COEFF = 0.01

    print("=" * 65)
    print("  JEPA PLANNING — SELF-SUPERVISED, NO DEPTH LABELS")
    print("=" * 65)

    model = JEPAPlanner(rep_dim=REP_DIM).to(dev)
    params = sum(p.numel() for p in model.online_encoder.parameters()) + \
             sum(p.numel() for p in model.predictor.parameters())
    print(f"  Params: {params:,}")

    optimizer = torch.optim.AdamW(
        list(model.online_encoder.parameters()) + list(model.predictor.parameters()),
        lr=LR, weight_decay=1e-5)

    rng = np.random.RandomState(42)
    t0 = time.time()

    print("\n  Training...")
    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        pairs = []
        for _ in range(TRAJ_PER_BATCH):
            traj = generate_trajectory(MAX_SCRAMBLE, rng)
            for d in range(1, len(traj)):
                pairs.append((traj[d], traj[d-1]))

        if len(pairs) > BATCH_SIZE:
            idx = rng.choice(len(pairs), BATCH_SIZE, replace=False)
            batch_pairs = [pairs[i] for i in idx]
        else:
            batch_pairs = pairs

        cur_ohs = torch.tensor(np.array([state_to_onehot(p[0]) for p in batch_pairs]),
                               dtype=torch.float32, device=dev)
        clr_ohs = torch.tensor(np.array([state_to_onehot(p[1]) for p in batch_pairs]),
                               dtype=torch.float32, device=dev)

        prediction, target, online_rep = model(cur_ohs, clr_ohs)
        jepa_loss = F.mse_loss(prediction, target)
        var_l = variance_loss(online_rep)
        cov_l = covariance_loss(online_rep)
        total_loss = jepa_loss + VAR_COEFF * var_l + COV_COEFF * cov_l

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            list(model.online_encoder.parameters()) + list(model.predictor.parameters()), 1.0)
        optimizer.step()
        model.update_target()

        if step % 10000 == 0:
            model.eval()
            with torch.no_grad():
                test_depths = [0, 1, 3, 5, 7, 10, 15, 20]
                norms = {}
                for d in test_depths:
                    ohs = [state_to_onehot(scramble(d, rng)[0]) for _ in range(200)]
                    t = torch.tensor(np.array(ohs), dtype=torch.float32, device=dev)
                    norms[d] = model.encode(t).norm(dim=-1).mean().item()
                all_ohs = []
                for d in [0,5,10,15,20]:
                    for _ in range(100):
                        all_ohs.append(state_to_onehot(scramble(d, rng)[0]))
                at = torch.tensor(np.array(all_ohs), dtype=torch.float32, device=dev)
                ar = model.encode(at)
                c = ar - ar.mean(0)
                S = torch.linalg.svdvals(c.float())
                Sn = S/S.sum()
                er = torch.exp(-(Sn*torch.log(Sn+1e-10)).sum()).item()
            shell_str = " ".join([f"d{d}={norms[d]:.2f}" for d in test_depths])
            print(f"  Step {step:>7}/{TOTAL_STEPS}  loss={total_loss.item():.4f} "
                  f"jepa={jepa_loss.item():.4f} var={var_l.item():.4f} "
                  f"ER={er:.1f}  {shell_str}  ({time.time()-t0:.0f}s)")

        if step % 50000 == 0:
            torch.save({"step": step,
                        "online_encoder": model.online_encoder.state_dict(),
                        "target_encoder": model.target_encoder.state_dict(),
                        "predictor": model.predictor.state_dict(),
                        }, f"jepa_planning_results/checkpoint_{step}.pt")

    torch.save({"online_encoder": model.online_encoder.state_dict(),
                "target_encoder": model.target_encoder.state_dict(),
                "predictor": model.predictor.state_dict(),
                }, "jepa_planning_results/final.pt")
    print(f"\n  Training done: {(time.time()-t0)/60:.1f} min")

    # ── Shell analysis ────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Did shells emerge WITHOUT labels?")
    print("=" * 65)
    model.eval()
    for d in [0,1,2,3,5,7,10,13,16,20]:
        ohs = [state_to_onehot(scramble(d, rng)[0]) for _ in range(2000)]
        t = torch.tensor(np.array(ohs), dtype=torch.float32, device=dev)
        with torch.no_grad():
            n = model.encode(t).norm(dim=-1).cpu().numpy()
        print(f"  d={d:>2}: norm={np.mean(n):.3f} +/- {np.std(n):.3f}")

    from scipy.stats import spearmanr
    all_d, all_n = [], []
    for d in [0,1,2,3,5,7,10,13,16,20]:
        for _ in range(500):
            s,_ = scramble(d, rng)
            oh = torch.tensor(state_to_onehot(s), dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad(): n = model.encode(oh).norm().item()
            all_d.append(d); all_n.append(n)
    corr, pval = spearmanr(all_d, all_n)
    print(f"\n  Spearman(depth, norm): r={corr:.4f} p={pval:.2e}")

    # ── A* test ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  A* with EMERGENT heuristic (no labels used in training)")
    print("=" * 65)

    def h_batch(states):
        ohs = np.array([state_to_onehot(s) for s in states])
        t = torch.tensor(ohs, dtype=torch.float32, device=dev)
        with torch.no_grad(): return model.encode(t).norm(dim=-1).cpu().numpy()

    def h_single(state):
        oh = torch.tensor(state_to_onehot(state), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad(): return model.encode(oh).norm().item()

    def state_key(s): return s.tobytes()

    def astar(start, max_nodes=500000, weight=1.0):
        if is_solved(start): return True, 0, 0, 0.0
        t0x=time.time(); counter=0; h0=h_single(start)
        heap=[(weight*h0, counter, 0, start)]
        visited={state_key(start)}; expanded=0
        while heap and expanded<max_nodes:
            f,_,g,cur=heapq.heappop(heap); expanded+=1
            nbrs=get_neighbors(cur); new_nbrs=[]
            for n in nbrs:
                k=state_key(n)
                if k not in visited:
                    visited.add(k)
                    if is_solved(n): return True, g+1, expanded, time.time()-t0x
                    new_nbrs.append(n)
            if new_nbrs:
                hvals=h_batch(new_nbrs)
                for n,hv in zip(new_nbrs, hvals):
                    counter+=1; heapq.heappush(heap, (g+1+weight*float(hv), counter, g+1, n))
        return False, -1, expanded, time.time()-t0x

    def bfs(start, max_nodes=500000):
        if is_solved(start): return True, 0, 0, 0.0
        t0x=time.time()
        from collections import deque
        q=deque([(start,0)]); visited={state_key(start)}; expanded=0
        while q and expanded<max_nodes:
            cur,depth=q.popleft(); expanded+=1
            for n in get_neighbors(cur):
                k=state_key(n)
                if k in visited: continue
                visited.add(k)
                if is_solved(n): return True, depth+1, expanded, time.time()-t0x
                q.append((n, depth+1))
        return False, -1, expanded, time.time()-t0x

    rng_test = np.random.RandomState(999)
    for d in [3, 5, 6, 7, 8]:
        N=15; bs=0; bn=[]; a1s=0; a1n=[]
        for i in range(N):
            state,_ = scramble(d, rng_test)
            ok,_,nodes,_ = bfs(state, 500000)
            if ok: bs+=1
            bn.append(nodes)
            ok,_,nodes,t = astar(state, 500000, weight=1.0)
            if ok: a1s+=1
            a1n.append(nodes)
            if (i+1)%5==0: print(f"    d={d} puzzle {i+1}/{N}")
        bm=np.mean(bn); a1m=np.mean(a1n)
        red=(1-a1m/bm)*100 if bm>0 else 0
        print(f"\n  DEPTH {d}:")
        print(f"    BFS:     {bs:>2}/{N}  nodes={bm:>10,.0f}")
        print(f"    A*(w=1): {a1s:>2}/{N}  nodes={a1m:>10,.0f}  reduction={red:+.1f}%")
        if a1s>bs: print(f"    >>> JEPA SOLVED {a1s-bs} MORE THAN BFS <<<")
        print()

    print("=" * 65)
    print("  DONE — Self-supervised planning heuristic experiment complete")
    print("=" * 65)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  Interrupted — checkpoints saved.")
    except Exception as e:
        print(f"\n  [FATAL] {e}")
        import traceback; traceback.print_exc()
