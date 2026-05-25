"""
JEPA Rank v3 — Wider encoder + deeper scrambles
Changes from v2:
  1. max_depth=25 (was 15)
  2. Encoder: 324->1024->512->128 (was 324->512->256->64)
  3. Value head: 128->256->1 (was 64->128->1)
  ~1.2M params total
"""
import sys,os,time,argparse,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,heapq
sys.path.insert(0,'/workspace/moonshot_v2')
from cube_env import MOVE_PERMS,apply_move,SOLVED,NUM_MOVES,scramble,state_to_onehot,is_solved,get_neighbors

class RankEncoderV3(nn.Module):
    def __init__(self,embed_dim=128):
        super().__init__()
        self.sticker_gates=nn.Parameter(torch.zeros(54))
        self.backbone=nn.Sequential(
            nn.Linear(324,1024),nn.LayerNorm(1024),nn.GELU(),
            nn.Linear(1024,512),nn.LayerNorm(512),nn.GELU(),
            nn.Linear(512,embed_dim))
        self.value_head=nn.Sequential(nn.Linear(embed_dim,256),nn.GELU(),nn.Linear(256,1))
    def forward(self,x):
        x=x.view(-1,54,6)
        g=torch.sigmoid(self.sticker_gates).unsqueeze(0).unsqueeze(-1)
        x=x*g;x=x.view(-1,324)
        emb=self.backbone(x);val=self.value_head(emb).squeeze(-1)
        return emb,val
    def heuristic(self,x):_,v=self.forward(x);return v
    def get_gate_values(self):
        with torch.no_grad():return torch.sigmoid(self.sticker_gates).cpu().numpy()

def vicreg_loss(z1,z2,lam_var=25.0,mu_cov=1.0,nu_inv=25.0):
    batch_size,dim=z1.shape
    inv_loss=F.mse_loss(z1,z2)
    def variance_term(z):
        std=torch.sqrt(z.var(dim=0)+1e-4)
        return torch.mean(F.relu(1.0-std))
    var_loss=variance_term(z1)+variance_term(z2)
    def covariance_term(z):
        zc=z-z.mean(dim=0);cov=(zc.T@zc)/(batch_size-1)
        off=cov.pow(2).sum()-cov.diagonal().pow(2).sum()
        return off/dim
    cov_loss=covariance_term(z1)+covariance_term(z2)
    total=nu_inv*inv_loss+lam_var*var_loss+mu_cov*cov_loss
    return total,inv_loss.item(),var_loss.item(),cov_loss.item()

def ranking_loss(val_far,val_closer,margin=1.0):
    return F.margin_ranking_loss(val_far,val_closer,target=torch.ones_like(val_far),margin=margin)

def generate_batch(batch_size,max_depth=25,rng=None):
    if rng is None:rng=np.random.RandomState()
    far_s,closer_s,far_d,closer_d=[],[],[],[]
    for _ in range(batch_size):
        depth=rng.randint(1,max_depth+1)
        state=SOLVED.copy();traj=[state.copy()]
        for _ in range(depth):
            move=rng.randint(0,NUM_MOVES);state=apply_move(state,move);traj.append(state.copy())
        idx=rng.randint(1,len(traj))
        far_s.append(state_to_onehot(traj[idx]));closer_s.append(state_to_onehot(traj[idx-1]))
        far_d.append(idx);closer_d.append(idx-1)
    return np.array(far_s,dtype=np.float32),np.array(closer_s,dtype=np.float32),np.array(far_d,dtype=np.float32),np.array(closer_d,dtype=np.float32)

def generate_multi_pair_batch(batch_size,max_depth=25,rng=None):
    if rng is None:rng=np.random.RandomState()
    far_s,closer_s,far_d,closer_d=[],[],[],[]
    for _ in range(batch_size):
        depth=rng.randint(2,max_depth+1)
        state=SOLVED.copy();traj=[state.copy()]
        for _ in range(depth):
            move=rng.randint(0,NUM_MOVES);state=apply_move(state,move);traj.append(state.copy())
        i=rng.randint(1,len(traj));j=rng.randint(0,i)
        far_s.append(state_to_onehot(traj[i]));closer_s.append(state_to_onehot(traj[j]))
        far_d.append(i);closer_d.append(j)
    return np.array(far_s,dtype=np.float32),np.array(closer_s,dtype=np.float32),np.array(far_d,dtype=np.float32),np.array(closer_d,dtype=np.float32)

@torch.no_grad()
def eval_greedy(encoder,depth,n_trials=30,max_steps=50,rng=None,device='cpu'):
    if rng is None:rng=np.random.RandomState(42)
    solved=0
    for _ in range(n_trials):
        state,_=scramble(depth,rng)
        for step in range(max_steps):
            if is_solved(state):solved+=1;break
            nbrs=get_neighbors(state)
            nbr_oh=torch.tensor(np.array([state_to_onehot(n) for n in nbrs]),dtype=torch.float32,device=device)
            h=encoder.heuristic(nbr_oh);state=nbrs[h.argmin().item()]
        else:
            if is_solved(state):solved+=1
    return solved,n_trials

@torch.no_grad()
def eval_astar(encoder,depth,n_trials=30,max_nodes=10000,rng=None,device='cpu'):
    if rng is None:rng=np.random.RandomState(42)
    solved=0;total_exp=0
    for _ in range(n_trials):
        state,_=scramble(depth,rng)
        if is_solved(state):solved+=1;continue
        counter=0;visited={state.tobytes()}
        oh=torch.tensor(state_to_onehot(state),dtype=torch.float32,device=device).unsqueeze(0)
        h0=encoder.heuristic(oh).item();heap=[(h0,counter,0,state)];expanded=0;found=False
        while heap and expanded<max_nodes:
            f,_,g,cur=heapq.heappop(heap);expanded+=1
            nbrs=get_neighbors(cur);new=[]
            for n in nbrs:
                k=n.tobytes()
                if k not in visited:
                    visited.add(k)
                    if is_solved(n):found=True;break
                    new.append(n)
            if found:solved+=1;total_exp+=expanded;break
            if new:
                no=torch.tensor(np.array([state_to_onehot(n) for n in new]),dtype=torch.float32,device=device)
                hv=encoder.heuristic(no).cpu().numpy()
                for n,h in zip(new,hv):counter+=1;heapq.heappush(heap,(g+1+float(h),counter,g+1,n))
        else:total_exp+=expanded
    return solved,n_trials,total_exp

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',type=str,default=None)
    parser.add_argument('--steps',type=int,default=300000)
    parser.add_argument('--batch',type=int,default=256)
    parser.add_argument('--lr',type=float,default=3e-4)
    parser.add_argument('--max_depth',type=int,default=25)
    parser.add_argument('--margin',type=float,default=1.0)
    parser.add_argument('--lam_rank',type=float,default=1.0)
    parser.add_argument('--lam_vic',type=float,default=0.1)
    parser.add_argument('--lam_reg',type=float,default=0.01)
    parser.add_argument('--eval_every',type=int,default=10000)
    parser.add_argument('--outdir',type=str,default='jepa_rank_v3_results')
    args=parser.parse_args()
    if args.device is None:dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:dev=torch.device(args.device)
    print(f'Device: {dev}')
    os.makedirs(args.outdir,exist_ok=True)
    log_file=open(os.path.join(args.outdir,'log.txt'),'w')
    def log(msg):print(msg);log_file.write(msg+'\n');log_file.flush()

    encoder=RankEncoderV3(embed_dim=128).to(dev)
    n_params=sum(p.numel() for p in encoder.parameters())
    log(f'Encoder params: {n_params:,}')
    log(f'Max scramble depth: {args.max_depth}')
    log(f'Training steps: {args.steps:,}')
    log(f'Architecture: 324->1024->512->128 embed, 128->256->1 value head')
    log('')

    optimizer=torch.optim.AdamW(encoder.parameters(),lr=args.lr,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps)
    rng=np.random.RandomState(42)
    best_solve=0;t0=time.time()

    for step in range(1,args.steps+1):
        if step%2==0:far_np,closer_np,far_d,closer_d=generate_multi_pair_batch(args.batch,max_depth=args.max_depth,rng=rng)
        else:far_np,closer_np,far_d,closer_d=generate_batch(args.batch,max_depth=args.max_depth,rng=rng)
        far_t=torch.tensor(far_np,device=dev);closer_t=torch.tensor(closer_np,device=dev)
        far_dt=torch.tensor(far_d,device=dev);closer_dt=torch.tensor(closer_d,device=dev)
        emb_far,val_far=encoder(far_t);emb_closer,val_closer=encoder(closer_t)
        loss_rank=ranking_loss(val_far,val_closer,margin=args.margin)
        loss_vic,inv_l,var_l,cov_l=vicreg_loss(emb_far,emb_closer)
        loss_reg=F.smooth_l1_loss(val_far,far_dt)+F.smooth_l1_loss(val_closer,closer_dt)
        loss=args.lam_rank*loss_rank+args.lam_vic*loss_vic+args.lam_reg*loss_reg
        optimizer.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(),1.0)
        optimizer.step();scheduler.step()

        if step%2000==0:
            elapsed=time.time()-t0;lr=scheduler.get_last_lr()[0]
            log(f'Step {step:>7d} | Loss {loss.item():.4f} (rank={loss_rank.item():.4f} vic={loss_vic.item():.4f} reg={loss_reg.item():.4f}) | h_far={val_far.mean().item():.2f} h_close={val_closer.mean().item():.2f} | LR {lr:.2e} | {elapsed:.0f}s')

        if step%args.eval_every==0:
            encoder.eval();log(f'\n--- Eval at step {step} ---')
            gates=encoder.get_gate_values()
            log(f'Gates: min={gates.min():.3f} max={gates.max():.3f} mean={gates.mean():.3f} std={gates.std():.3f}')
            for d in [5,7,10,15]:
                s,n=eval_greedy(encoder,d,n_trials=30,device=dev,rng=np.random.RandomState(999))
                log(f'  Greedy  d={d:>2}: {s}/{n} ({s/n*100:.0f}%)')
            for d in [7,10,15]:
                s,n,exp=eval_astar(encoder,d,n_trials=30,max_nodes=10000,device=dev,rng=np.random.RandomState(999))
                log(f'  A*10K   d={d:>2}: {s}/{n} ({s/n*100:.0f}%)  expanded={exp}')
            total_s=sum(eval_greedy(encoder,d,n_trials=30,device=dev,rng=np.random.RandomState(999))[0] for d in [5,7,10])
            if total_s>best_solve:
                best_solve=total_s
                torch.save({'encoder':encoder.state_dict(),'step':step,'loss':loss.item(),'gates':gates,'best_solve':best_solve},os.path.join(args.outdir,'best.pt'))
                log(f'  ** New best: combined_solve={best_solve}/90 **')
            log('');encoder.train()

    gates=encoder.get_gate_values()
    torch.save({'encoder':encoder.state_dict(),'step':args.steps,'loss':loss.item(),'gates':gates},os.path.join(args.outdir,'final.pt'))
    np.save(os.path.join(args.outdir,'gate_values.npy'),gates)

    encoder.eval()
    log('\n'+'='*60);log('FINAL EVALUATION');log('='*60)
    for d in [3,5,7,8,10,12,15]:
        s,n=eval_greedy(encoder,d,n_trials=30,device=dev,rng=np.random.RandomState(777))
        log(f'  Greedy  d={d:>2}: {s}/{n} ({s/n*100:.0f}%)')
    for d in [5,7,8,10,12,15,17,20]:
        s,n,exp=eval_astar(encoder,d,n_trials=30,max_nodes=500000,device=dev,rng=np.random.RandomState(777))
        log(f'  A*500K  d={d:>2}: {s}/{n} ({s/n*100:.0f}%)  avg_expanded={exp//max(n,1)}')
    log('\n'+'='*60);log('VALUE CALIBRATION');log('='*60)
    for d in [0,1,3,5,7,10,15,20,25]:
        vals=[]
        for _ in range(50):
            if d==0:state=SOLVED.copy()
            else:state,_=scramble(d,np.random.RandomState())
            oh=torch.tensor(state_to_onehot(state),dtype=torch.float32,device=dev).unsqueeze(0)
            vals.append(encoder.heuristic(oh).item())
        log(f'  d={d:>2}: h = {np.mean(vals):.3f} +/- {np.std(vals):.3f}')
    log('\nSTICKER GATES:')
    face_names=['Up','Down','Front','Back','Left','Right']
    for fi,fn in enumerate(face_names):
        fg=gates[fi*9:(fi+1)*9]
        for row in range(3):
            cells=[f'{fg[row*3+c]:.2f}' for c in range(3)]
            log(f'  {fn if row==1 else "":>6s}  {" ".join(cells)}')
    log_file.close();print('\nDone.')

if __name__=='__main__':main()
