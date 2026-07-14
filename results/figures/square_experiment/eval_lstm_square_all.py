#!/usr/bin/env python3
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.stats import chi2

# ============================================================
# PATHS
# ============================================================
DATA_PATH  = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/square_strong_QR.npz"
)
MODEL_PATH = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/lstm_square.pt"
)
OUT_DIR = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/plots"
)
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
D = np.load(DATA_PATH, allow_pickle=True)
X = D["X"]
y = D["y"]
df = D["df"]

# unpack raw (مباشرة حسب الترتيب)
t        = df[:,0]
q_true   = df[:,1]
q_noisyQ = df[:,2]
q_meas   = df[:,3]
innovation = df[:,4]
dinv     = df[:,5]
qdot     = df[:,6]
sigma_Q_true = df[:,7]
sigma_R_true = df[:,8]

# ============================================================
# LOAD MODEL
# ============================================================
state = torch.load(MODEL_PATH, map_location="cpu")
Xm, Xs = state["Xm"], state["Xs"]

class LSTM_QR(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(6,128,2,batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,2)
        )
    def forward(self,x):
        o,_ = self.lstm(x)
        return self.fc(o[:,-1,:])

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTM_QR().to(device)
model.load_state_dict(state["state"])
model.eval()

# ============================================================
# LSTM PREDICTION
# ============================================================
Xn = (X - Xm) / Xs
preds=[]
batch=200
with torch.no_grad():
    for i in range(0,len(Xn),batch):
        xb = torch.tensor(Xn[i:i+batch],dtype=torch.float32).to(device)
        preds.append(model(xb).cpu().numpy())
y_pred = np.concatenate(preds)

sigma_Q_lstm = np.zeros_like(sigma_Q_true)
sigma_R_lstm = np.zeros_like(sigma_R_true)
WIN = X.shape[1]
sigma_Q_lstm[WIN:] = y_pred[:,0]
sigma_R_lstm[WIN:] = y_pred[:,1]
sigma_Q_lstm[:WIN] = np.mean(sigma_Q_true)
sigma_R_lstm[:WIN] = np.mean(sigma_R_true)

# ============================================================
# KF IMPLEMENTATION
# ============================================================
def kf(q_meas, sQ, sR, q_true):
    N=len(q_meas)
    x=0.0; P=1.0
    x_est=np.zeros(N)
    nis=np.zeros(N)
    nees=np.zeros(N)
    for k in range(N):
        Q=sQ[k]**2 + 1e-9
        R=sR[k]**2 + 1e-9
        x_pred=x
        P_pred=P+Q
        inn=q_meas[k]-x_pred
        S=P_pred+R
        K=P_pred/S
        x=x_pred+K*inn
        P=(1-K)*P_pred
        x_est[k]=x
        nis[k]=inn**2/S
        nees[k]=(q_true[k]-x)**2/P
    return x_est, nis, nees

# STATIC KF
Q_static=np.mean(sigma_Q_true)
R_static=np.mean(sigma_R_true)
x_static, nis_static, nees_static = kf(
    q_meas,
    np.ones_like(sigma_Q_true)*Q_static,
    np.ones_like(sigma_R_true)*R_static,
    q_true
)

# SAGE–HUSA
def sage_husa(q_meas, q_true, lam=0.97):
    N=len(q_meas)
    x=0.0; P=1.0
    Qe=0.05; Re=0.05
    x_est=np.zeros(N)
    nis=np.zeros(N)
    nees=np.zeros(N)
    Qs=np.zeros(N)
    Rs=np.zeros(N)
    for k in range(N):
        x_pred=x
        P_pred=P+Qe
        inn=q_meas[k]-x_pred
        S=P_pred+Re
        K=P_pred/S
        x=x_pred+K*inn
        P=(1-K)*P_pred
        if k < N-1:
            Re = lam*Re + (1-lam)*(inn**2)
            Qe = lam*Qe + (1-lam)*(K*(inn**2))
        x_est[k]=x
        nis[k]=inn**2/S
        nees[k]=(q_true[k]-x)**2/P
        Qs[k]=Qe; Rs[k]=Re
    return x_est, nis, nees, Qs, Rs

x_sh, nis_sh, nees_sh, Q_sh, R_sh = sage_husa(q_meas, q_true)

# LSTM KF
x_lstm, nis_lstm, nees_lstm = kf(q_meas, sigma_Q_lstm, sigma_R_lstm, q_true)

# ============================================================
# METRICS
# ============================================================
rmse_static = np.sqrt(mean_squared_error(q_true, x_static))
rmse_sh     = np.sqrt(mean_squared_error(q_true, x_sh))
rmse_lstm   = np.sqrt(mean_squared_error(q_true, x_lstm))

mean_nis_static = np.mean(nis_static)
mean_nis_sh     = np.mean(nis_sh)
mean_nis_lstm   = np.mean(nis_lstm)

mean_nees_static = np.mean(nees_static)
mean_nees_sh     = np.mean(nees_sh)
mean_nees_lstm   = np.mean(nees_lstm)

# ============================================================
# CORRECT NIS/NEES BOUNDS (df=1)
# ============================================================
nis_low  = chi2.ppf(0.025,1)
nis_high = chi2.ppf(0.975,1)
nees_low, nees_high = nis_low, nis_high

# ============================================================
# PRINT RESULTS
# ============================================================
print("=========== IEEE COMPARISON TABLE ===========")
print(f"RMSE static KF      : {rmse_static:.6f}")
print(f"RMSE Sage–Husa      : {rmse_sh:.6f}")
print(f"RMSE LSTM adaptive  : {rmse_lstm:.6f}")
print("----------------------------------------------")
print(f"NIS static          : {mean_nis_static:.3f}")
print(f"NIS Sage–Husa       : {mean_nis_sh:.3f}")
print(f"NIS LSTM adaptive   : {mean_nis_lstm:.3f}")
print(f"NIS bounds          : [{nis_low:.3f}, {nis_high:.3f}]")
print("----------------------------------------------")
print(f"NEES static         : {mean_nees_static:.3f}")
print(f"NEES Sage–Husa      : {mean_nees_sh:.3f}")
print(f"NEES LSTM adaptive  : {mean_nees_lstm:.3f}")
print(f"NEES bounds         : [{nees_low:.3f}, {nees_high:.3f}]")
print("==============================================")

# ============================================================
# 3×3 PLOT GRID
# ============================================================

plt.figure(figsize=(18,12))

plt.subplot(3,3,1)
plt.plot(q_true); plt.title("Square wave (q_true)")

plt.subplot(3,3,2)
plt.plot(q_noisyQ,label="noisy Q")
plt.plot(q_meas,label="meas",alpha=0.6)
plt.legend(); plt.title("Noisy signals")

plt.subplot(3,3,3)
plt.plot(innovation,label="innovation")
plt.plot(dinv,label="Δinnovation",alpha=0.6)
plt.legend(); plt.title("Innovation")

plt.subplot(3,3,4)
plt.plot(q_true,label="true")
plt.plot(x_static,label="static")
plt.plot(x_sh,label="SH")
plt.plot(x_lstm,label="LSTM")
plt.legend(); plt.title("Tracking")

plt.subplot(3,3,5)
plt.plot(q_true-x_static,label="static")
plt.plot(q_true-x_sh,label="SH")
plt.plot(q_true-x_lstm,label="LSTM")
plt.legend(); plt.title("Tracking Error")

plt.subplot(3,3,6)
plt.plot(sigma_Q_true,label="Q true")
plt.plot(sigma_Q_lstm,label="Q LSTM")
plt.plot(Q_sh,label="Q SH")
plt.axhline(Q_static,color="red",linestyle="--",label="Q static")
plt.legend(); plt.title("Process Noise Q")

plt.subplot(
 3,3,7)
plt.plot(sigma_R_true,label="R true")
plt.plot(sigma_R_lstm,label="R LSTM")
plt.plot(R_sh,label="R SH")
plt.axhline(R_static,color="red",linestyle="--",label="R static")
plt.legend(); plt.title("Measurement Noise R")

plt.subplot(3,3,8)
plt.plot(nis_static,label="static")
plt.plot(nis_sh,label="SH")
plt.plot(nis_lstm,label="LSTM")
plt.axhline(nis_low,color="green",linestyle="--")
plt.axhline(nis_high,color="green",linestyle="--")
plt.legend(); plt.title("NIS (df=1 bounds)")

plt.subplot(3,3,9)
plt.plot(nees_static,label="static")
plt.plot(nees_sh,label="SH")
plt.plot(nees_lstm,label="LSTM")
plt.axhline(nees_low,color="green",linestyle="--")
plt.axhline(nees_high,color="green",linestyle="--")
plt.legend(); plt.title("NEES (df=1 bounds)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,"grid_3x3.png"))
plt.close()

print("\nSaved:", os.path.join(OUT_DIR,"grid_3x3.png"))

