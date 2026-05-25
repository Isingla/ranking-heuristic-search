import numpy as np

SOLVED = np.zeros(54, dtype=int)
NUM_MOVES = 18

color_int = 0

# loop to create solved rubix cube 
for i in range(6):
    for j in range(9):
        SOLVED[(i * 9) + j] = color_int
    color_int += 1


def is_solved(cube_state):
    return np.array_equal(SOLVED, cube_state)

def state_to_onehot(cube_state):
    onehot = []
    for color in cube_state:
        row = np.zeros(6)
        row[color] = 1
        onehot.append(row)
    return np.array(onehot).flatten()


def apply_move(cube_state, move_idx):
    return cube_state[MOVE_PERMS[move_idx]]



# ============================================
# ALL 6 FACE PERMUTATIONS
# ============================================

# --- U (Up clockwise) --- you already built this ---
U = list(range(54))
# Face rotation
U[0]=6; U[1]=3; U[2]=0; U[3]=7; U[4]=4; U[5]=1; U[6]=8; U[7]=5; U[8]=2
# Edge swaps
U[45]=18; U[46]=19; U[47]=20
U[33]=47; U[34]=46; U[35]=45
U[38]=35; U[37]=34; U[36]=33
U[18]=38; U[19]=37; U[20]=36
U = np.array(U)

# --- D (Down clockwise) ---
D = list(range(54))
# Face rotation (positions 9-17)
D[9]=15; D[10]=12; D[11]=9; D[12]=16; D[13]=13; D[14]=10; D[15]=17; D[16]=14; D[17]=11
# Edge swaps: Front bottom → Left bottom → Back bottom → Right bottom
D[36]=24; D[37]=25; D[38]=26
D[33]=36; D[34]=37; D[35]=38
D[47]=33; D[46]=34; D[45]=35
D[24]=45; D[25]=46; D[26]=47
D = np.array(D)

# --- F (Front clockwise) ---
F = list(range(54))
# Face rotation (positions 18-26)
F[18]=24; F[19]=21; F[20]=18; F[21]=25; F[22]=22; F[23]=19; F[24]=26; F[25]=23; F[26]=20
# Edge swaps: Up bottom → Right left col → Down top → Left right col
F[45]=6; F[48]=7; F[51]=8
F[17]=45; F[16]=48; F[15]=51
F[44]=15; F[41]=16; F[38]=17
F[6]=38; F[7]=41; F[8]=44
F = np.array(F)

# --- B (Back clockwise) ---
B = list(range(54))
# Face rotation (positions 27-35)
B[27]=33; B[28]=30; B[29]=27; B[30]=34; B[31]=31; B[32]=28; B[33]=35; B[34]=32; B[35]=29
# Edge swaps: Up top → Left left col → Down bottom → Right right col
B[36]=0; B[39]=1; B[42]=2
B[9]=36; B[10]=39; B[11]=42
B[53]=9; B[50]=10; B[47]=11
B[0]=47; B[1]=50; B[2]=53
B = np.array(B) 

# --- L (Left clockwise) ---
L = list(range(54))
# Face rotation (positions 36-44)
L[36]=42; L[37]=39; L[38]=36; L[39]=43; L[40]=40; L[41]=37; L[42]=44; L[43]=41; L[44]=38
# Edge swaps: Up left col → Front left col → Down left col → Back right col
L[18]=0; L[21]=3; L[24]=6
L[9]=18; L[12]=21; L[15]=24
L[35]=9; L[32]=12; L[29]=15
L[0]=29; L[3]=32; L[6]=35
L = np.array(L)

# --- R (Right clockwise) ---
R = list(range(54))
# Face rotation (positions 45-53)
R[45]=51; R[46]=48; R[47]=45; R[48]=52; R[49]=49; R[50]=46; R[51]=53; R[52]=50; R[53]=47
# Edge swaps: Up right col → Back left col → Down right col → Front right col
R[27]=2; R[30]=5; R[33]=8
R[17]=27; R[14]=30; R[11]=33
R[20]=11; R[23]=14; R[26]=17
R[2]=20; R[5]=23; R[8]=26
R = np.array(R)

# ============================================
# GENERATE ALL 18 MOVES (CW, CCW, 180°)
# ============================================

MOVE_NAMES = []
MOVE_PERMS = []

for name, cw_perm in [("U",U), ("D",D), ("F",F), ("B",B), ("L",L), ("R",R)]:
    ccw_perm = cw_perm[cw_perm[cw_perm]]    # 3x clockwise = counterclockwise
    half_perm = cw_perm[cw_perm]              # 2x clockwise = 180°
    
    MOVE_NAMES.append(name)
    MOVE_PERMS.append(cw_perm)
    
    MOVE_NAMES.append(name + "'")
    MOVE_PERMS.append(ccw_perm)
    
    MOVE_NAMES.append(name + "2")
    MOVE_PERMS.append(half_perm)

def get_neighbors(cube_state):
    neighbors = []
    for i in range(NUM_MOVES):
        neighbors.append(apply_move(cube_state, i))
    return neighbors

def scramble(depth):
    cube_state = SOLVED.copy()
    moves = []
    for i in range(depth):
        rand_move = np.random.randint(0, NUM_MOVES)
        cube_state = apply_move(cube_state, rand_move)
        moves.append(rand_move)
    return cube_state, moves

def generate_trajectory(depth):
    state = SOLVED.copy()
    trajectory = [state_to_onehot(state)]
    for _ in range(depth):
        move = np.random.randint(0, NUM_MOVES)
        state = apply_move(state, move)
        trajectory.append(state_to_onehot(state))
    return trajectory
    