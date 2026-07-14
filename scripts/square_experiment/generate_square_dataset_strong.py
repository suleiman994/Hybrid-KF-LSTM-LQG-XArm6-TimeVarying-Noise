#!/usr/bin/env python3
import numpy as np
import pandas as pd
import os

# ======================================
# PARAMETERS
# ======================================
T = 15000
amp = 1.0
period = 700
np.random.seed(42)

# ======================================
# 1) GENERATE SQUARE WAVE
# ======================================
q_true = np.zeros(T)
for i in range(T):
    if (i // period) % 2 == 0:
        q_true[i] = amp
    else:
        q_true[i] = -amp

# velocity
qdot = np.diff(q_true, prepend=q_true[0])

# ======================================
# 2) SUPER NONSTATIONARY NOISE (20-level)
# ======================================
levels_Q = np.linspace(0.01, 0.35, 20)
levels_R = np.linspace(0.02, 0.40, 20)[::-1]

sigma_Q = np.zeros(T)
sigma_R = np.zeros(T)

block = T // 20
for i in range(20):
    sigma_Q[i*block:(i+1)*block] = levels_Q[i]
    sigma_R[i*block:(i+1)*block] = levels_R[i]

# add micro random variations
sigma_Q += 0.1 * np.abs(np.sin(np.linspace(0, 20*np.pi, T)))
sigma_R += 0.1 * np.abs(np.cos(np.linspace(0, 15*np.pi, T)))

# ======================================
# 3) MULTIMODAL NOISE
# ======================================
gauss_Q = np.random.randn(T)
laplace_Q = np.random.laplace(0, 1, T)
mixed_Q = 0.5*gauss_Q + 0.5*laplace_Q

gauss_R = np.random.randn(T)
laplace_R = np.random.laplace(0, 1, T)
mixed_R = 0.6*gauss_R + 0.4*laplace_R

# noisy signals
q_noisyQ = q_true + mixed_Q * sigma_Q
q_meas   = q_true + mixed_R * sigma_R

innovation = q_meas - q_noisyQ
dinv = np.diff(innovation, prepend=innovation[0])

# ======================================
# SAVE RAW CSV
# ======================================
df = np.column_stack([
    np.arange(T),
    q_true,
    q_noisyQ,
    q_meas,
    innovation,
    dinv,
    qdot,
    sigma_Q,
    sigma_R
])

SAVE_CSV = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/square_strong.csv"
)
pd.DataFrame(df).to_csv(SAVE_CSV, index=False)

print("Saved strong dataset →", SAVE_CSV)

# ======================================
# BUILD SEQUENCES (X,Y)
# ======================================
WIN = 50
X = []
Y = []

for i in range(WIN, T):
    block = np.column_stack([
        q_true[i-WIN:i],
        q_noisyQ[i-WIN:i],
        q_meas[i-WIN:i],
        innovation[i-WIN:i],
        dinv[i-WIN:i],
        qdot[i-WIN:i]
    ])
    X.append(block)
    Y.append([sigma_Q[i], sigma_R[i]])

X = np.array(X)
Y = np.array(Y)

SAVE_NPZ = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/square_strong_QR.npz"
)
np.savez_compressed(SAVE_NPZ, X=X, y=Y, df=df)

print("Saved NPZ →", SAVE_NPZ)
print("X:", X.shape, "Y:", Y.shape)

