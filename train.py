import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import time
from cube_env import SOLVED, scramble, state_to_onehot, apply_move, NUM_MOVES, is_solved, get_neighbors, generate_trajectory

class MyEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        # 54 gates, one per sticker, learns which stickers matter
        self.sticker_gates = nn.Parameter(torch.zeros(54))

        # backbone compresses 324 input down to 256 dim embedding
        self.backbone = nn.Sequential(
            nn.Linear(324, 3072), nn.LayerNorm(3072), nn.GELU(),
            nn.Linear(3072, 1536), nn.LayerNorm(1536), nn.GELU(),
            nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, embed_dim),
        )

        # takes the 256 embedding and outputs 1 number (the h value)
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, 1),
        )
    
    def forward(self, x):
        # gate the stickers before anything else
        x = x.reshape(-1, 54, 6)
        g = torch.sigmoid(self.sticker_gates)
        g = g.reshape(1, 54, 1)
        x = x * g
        x = x.reshape(-1, 324)

        emb = self.backbone(x)
        val = self.value_head(emb).squeeze(-1)

        return emb, val
    
    def heuristic(self, x):
        # just returns h value, used during A* search
        _, v = self.forward(x)
        return v
    
    def get_gate_values(self):
        # returns gate values as numpy array for inspection
        with torch.no_grad():
            return torch.sigmoid(self.sticker_gates).cpu().numpy()


# h(far) should be bigger than h(closer) by at least the margin
def ranking_loss(h_far, h_closer, margin=1.0):
    difference = h_far - h_closer
    result = margin - difference
    return torch.clamp(result, min=0).mean()

# mse between paired embeddings, keeps nearby states close
def invariance_loss(z1, z2):
    return F.mse_loss(z1, z2)

# each embedding dim needs std >= 1 across the batch, prevents collapse
def variance_loss(z):
    std = z.std(dim=0)
    std = torch.clamp(1.0 - std, min=0)
    return std.mean()

# penalizes correlated dimensions so each dim encodes something different      
def covariance_loss(z):
    N = z.shape[0]
    z_centered = z - z.mean(dim=0)
    sigma = (z_centered.T @ z_centered) / (N - 1)
    total = sigma.pow(2).sum()
    diagonal = sigma.diagonal().pow(2).sum()
    off_diagonal = total - diagonal
    return off_diagonal / z.shape[1]

# combines all three vicreg terms
def vicreg_loss(z1, z2):
    inv = invariance_loss(z1, z2)
    var = variance_loss(z1) + variance_loss(z2)
    cov = covariance_loss(z1) + covariance_loss(z2)
    total = 25.0 * inv + 25.0 * var + 1.0 * cov
    return total


# generates pairs of (far, closer) states from scramble trajectories
def generate_batch(batch_size, max_depth=10):
    far_states = []
    closer_states = []
    far_depths = []
    closer_depths = []
    
    for i in range(batch_size):
        depth = np.random.randint(1, max_depth + 1)
        trajectory = generate_trajectory(depth)
        rand_point = np.random.randint(1, len(trajectory))

        far_states.append(trajectory[rand_point])
        far_depths.append(rand_point)
        closer_states.append(trajectory[rand_point - 1])
        closer_depths.append(rand_point - 1)

    return (np.array(far_states, dtype=np.float32),
            np.array(closer_states, dtype=np.float32),
            np.array(far_depths, dtype=np.float32),
            np.array(closer_depths, dtype=np.float32))


# training config
num_steps = 200000
batch_size = 32
max_depth = 10

model = MyEncoder()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps)
t0 = time.time()

for step in range(num_steps):
    far_s, closer_s, far_d, closer_d = generate_batch(batch_size, max_depth=max_depth)

    far_t = torch.tensor(far_s)
    closer_t = torch.tensor(closer_s)
    far_dt = torch.tensor(far_d)
    closer_dt = torch.tensor(closer_d)

    emb_far, val_far = model(far_t)
    emb_closer, val_closer = model(closer_t)
    
    loss_rank = ranking_loss(val_far, val_closer)
    loss_vic = vicreg_loss(emb_far, emb_closer)
    loss_reg = F.smooth_l1_loss(val_far, far_dt) + F.smooth_l1_loss(val_closer, closer_dt)
    total_loss = 1.0 * loss_rank + 0.1 * loss_vic + 0.01 * loss_reg

    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    if step % 1000 == 0:
        elapsed = time.time() - t0
        lr = scheduler.get_last_lr()[0]
        print(f"Step {step:>7d} | Loss {total_loss.item():.4f} "
              f"(rank={loss_rank.item():.4f} vic={loss_vic.item():.4f} "
              f"reg={loss_reg.item():.4f}) | LR {lr:.2e} | {elapsed:.0f}s")

    if step % 10000 == 0 and step > 0:
        torch.save({
            'encoder': model.state_dict(),
            'step': step,
            'loss': total_loss.item(),
            'gates': model.get_gate_values(),
        }, f'checkpoint_step{step}.pt')
        print(f"  Saved checkpoint at step {step}")