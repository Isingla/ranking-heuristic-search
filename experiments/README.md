# Experiments — How I Got Here

this folder has all the versions of the model, in order. each one taught me something that led to the next.

---

## v1 — JEPA with MSE Loss (the original idea)

**file:** `v1_jepa_mse.py`

this was the first attempt. inspired by Yann LeCun's JEPA framework. the idea was to predict what "one step closer to solved" looks like as a 64-dimensional embedding vector, then use the distance between predicted and actual embeddings to guide A* search.

used an EMA (exponential moving average) target encoder to prevent collapse — basically a slowly-updating copy of the main encoder.

**results:**
- d=5: 100% ✓
- d=7: 63% 
- d=8: 33%

worked okay at shallow depths but fell apart beyond d=7. two agents with different training regimes combined in a cascade got it to maybe 64% at d=7. not great.

**what i learned:** predicting a 64-dim vector exactly is really hard. small errors in any dimension compound when A* expands thousands of nodes. the network needs to get all 64 numbers right, not just most of them.

---

## sticker gates experiment (between v1 and v2)

not a separate training script but worth mentioning. i added 54 learnable gate parameters to the encoder — one per sticker. the idea was the network might be wasting capacity looking at stickers that dont matter.

the gates converged to this pattern on every face:

```
0.31  0.62  0.31      corner  EDGE   corner
0.61  0.22  0.61      EDGE   center  EDGE
0.31  0.62  0.31      corner  EDGE   corner
```

the network figured out on its own that center stickers never move. nobody told it that. this was cool but the gated model actually performed WORSE on A* search — static gates throw away info that occasionally matters during deep search.

the real takeaway was that the problem wasnt the input representation. it was the loss function.

---

## v2 — Ranking Loss + VICReg, 324K params (the breakthrough)

**file:** `v2_ranking_324k.py`

read the NeurIPS 2023 paper by Chrestien et al — "Optimize Planning Heuristics to Rank, not to Estimate Cost-to-Goal." their point: A* search only needs correct ordering of states, not exact distance estimates. ranking loss directly optimizes what A* cares about.

changed three things:
1. replaced MSE embedding prediction with margin ranking loss on a scalar output
2. replaced the EMA target encoder with VICReg for collapse prevention  
3. network now outputs 1 number (h value) instead of predicting a 64-dim embedding

same architecture size as v1 (~324K params). same training data. same everything else.

**results:**
```
         JEPA v1    Ranking v2
d=5      100%       100%
d=7       63%       100%
d=8       33%       100%
d=10       —        100% (913 nodes avg)
d=12       —         97%
d=15       —         57%
```

0% to 100% at d=8 just from changing the loss function. this was the moment i realized ranking loss was the key insight. the architecture doesnt matter as much as what you optimize for.

also did a depth test and found the ceiling: d=12 at 97%, d=15 at 57%, d=17 at 7%, d=20 at 0%. the value calibration showed h-values compressing above d=10 — the network couldnt distinguish states that are 12 vs 15 moves away.

---

## v3 — Scaled Up, 1.2M params (pushing deeper)

**file:** `v3_ranking_1.2m.py`

two changes to push past the d=12 ceiling:
1. wider encoder (324→1024→512→128 instead of 324→512→256→64)
2. train on scrambles up to depth 25 instead of 15

300K training steps on a 4090.

**results:**
```
         v2 (324K)   v3 (1.2M)
d=8      100% (17)   100% (10)      ← fewer nodes
d=10     100% (913)  100% (743)
d=12      97% (53K)  100% (5K)      ← 10x fewer nodes AND caught the missed puzzle
d=15      57% (306K)  80% (148K)
d=17       7% (483K)  53% (301K)
d=20       0%         27% (398K)    ← first time solving any d=20 puzzles
```

every depth improved. d=12 went from 97% to 100% with 10x fewer nodes. d=20 went from impossible to 27% — 8 out of 30 puzzles solved. 

the value calibration still showed compression above d=15 tho. h=15.0 at d=15 vs h=15.7 at d=20 — not enough separation.

the scaling hypothesis was working: more params + deeper training = deeper solves. just needed to push further.

---

## v4 — Curriculum Training, 6.9M params (God's Number)

**file:** `v4_ranking_6.9m.py`

three changes:
1. much wider encoder (324→3072→1536→512→256)
2. curriculum training — start easy, get harder:
   - steps 0-100K: depth 1-10 only
   - steps 100K-200K: depth 1-15
   - steps 200K-350K: depth 1-20
   - steps 350K-500K: depth 1-25
   - steps 500K-600K: depth 1-30
3. 600K total steps, batch size 512

the curriculum was the new idea here. training on depth 1-30 from the start gives the network noisy gradients from deeply scrambled states it cant make sense of yet. starting on depth 1-10 lets it master the basics first, then progressively extend. like learning algebra before calculus.

**results:**
```
         v2 (324K)   v3 (1.2M)    v4 (6.9M)
d=8      100% (17)   100% (10)    100% (8)
d=10     100% (913)  100% (743)   100% (413)
d=12      97% (53K)  100% (5K)    100% (1,978)
d=15      57%         80%         100% (46,723)
d=17       7%         53%         100% (116,771)
d=20       0%         27%         100% (174,603)   ← GOD'S NUMBER
```

100% solve rate at every depth through d=20. God's Number. the theoretical maximum scramble distance on a Rubik's Cube.

the sticker gates also went way harder at this scale — centers dropped to 0.00 (literally zero, completely off). edges at 0.66, corners at 0.35. same pattern as before but more extreme.

value calibration:
```
d= 0: h =  0.402
d= 1: h =  1.402
d= 5: h =  5.646
d=10: h = 13.117
d=15: h = 15.979
d=20: h = 16.854
```

still compresses at high depths but A* doesnt care — it only needs locally correct rankings among 18 neighbors, not globally perfect calibration.

---

## the scaling story in one table

| version | params | training depth | 100% ceiling | d=20 solve rate |
|---------|--------|---------------|-------------|-----------------|
| v1 (JEPA) | 324K | 1-15 | d=5 | — |
| v2 (ranking) | 324K | 1-15 | d=10 | 0% |
| v3 | 1.2M | 1-25 | d=12 | 27% |
| v4 | 6.9M | 1-30 (curriculum) | **d=20** | **100%** |

same loss function from v2 onward. same training procedure. only scale and curriculum changed. the architecture and loss are solved — this is purely a scaling problem now.

---

## what id do next

1. replicate on Sokoban (different domain, same framework — proves generality)
2. try molecular optimization (drug lead optimization as trajectory search)
3. bigger model (~20-50M params) to see if solve efficiency keeps improving
4. proper DeepCubeA comparison on identical test sets
