#!/usr/bin/env python3
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')   # حفظ بدون GUI
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from scipy.stats import chi2

BASE = os.path.expanduser('~/hybrid_kf_lstm_exp')

CSV = os.path.join(BASE, 'data/joint2_slow_QRnoise_20lvl.csv')
NPZ_DS = os.path.join(BASE, 'data/lstm_joint2_QR_plus_innov.npz')
CKPT = os.path.join(BASE, 'models/lstm_joint2_qr_plus_innov.pt')

OUT = os.path.join(BASE, 'figures_offline')
os.makedirs(OUT, exist_ok=True)

# ============================================================
# ======================== Load CSV ===========================
# ============================================================
df = pd.read_csv(CSV)
t = df['time'].values - df['time'].iloc[0]
q_true_full = df['q_true'].values
q_meas_full = df['q_meas'].values
sigma_Q_true = df['sigma_Q'].values
sigma_R_true = df['sigma_R'].values

dt_seq = np.diff(t)

# ============================================================
# ======================== Load Dataset =======================
# ============================================================
DS = np.load(NPZ_DS)
X = DS['X']
y = DS['y']

offset = 50
t = t[offset:]
q_true = q_true_full[offset:]
q_meas = q_meas_full[offset:]
sigma_Q_true = sigma_Q_true[offset:]
sigma_R_true = sigma_R_true[offset:]

# ============================================================
# ======================== LSTM Model =========================
# ============================================================
class LSTM_QR(nn.Module):
    def __init__(self, in_dim=4, hid=128, layers=2, out_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hid,64),
            nn.ReLU(),
            nn.Linear(64,out_dim)
        )
    def forward(self,x):
        o,_ = self.lstm(x)
        return self.fc(o[:,-1,:])

ck = torch.load(CKPT, map_location='cpu')
model = LSTM_QR()
model.load_state_dict(ck['state_dict'])
model.eval()

X_mean = ck['x_mean']
X_std  = ck['x_std']
Xn = (X - X_mean) / X_std

with torch.no_grad():
    preds = model(torch.tensor(Xn, dtype=torch.float32)).numpy()

Q_pred = preds[:,0]
R_pred = preds[:,1]

# ============================================================
# ======================= Kalman Filter =======================
# ============================================================
def run_kf(q_meas, Q_seq, R_seq, adaptive=True):
    N=len(q_meas)
    x=np.zeros((2,1))
    P=np.eye(2)*0.1
    H=np.array([[1,0]])

    q_est=[]; NIS=[]; NEES=[]
    for i in range(N):
        dt = dt_seq[i-1] if i>0 else dt_seq[0]
        A = np.array([[1,dt],[0,1]])

        if adaptive:
            Qk = np.diag([Q_seq[i],Q_seq[i]])
            Rk = R_seq[i]
        else:
            Qk = np.diag([Q_seq,Q_seq])
            Rk = R_seq

        x = A@x
        P = A@P@A.T + Qk

        z=np.array([[q_meas[i]]])
        yk=z - H@x
        S=H@P@H.T + Rk
        K=(P@H.T)/S

        x = x + K@yk
        P = (np.eye(2)-K@H) @ P

        q_est.append(x[0,0])
        NIS.append(float(yk.T @ np.linalg.inv(S) @ yk))
        err = x - np.array([[q_true[i]],[0]])
        NEES.append(float(err.T @ np.linalg.inv(P) @ err))

    return np.array(q_est), np.array(NIS), np.array(NEES)

# ============================================================
# ======================= Run Static + Adaptive KF ============
# ============================================================
Q_const=np.mean(Q_pred)
R_const=np.mean(R_pred)

kf_q, kf_NIS, kf_NEES   = run_kf(q_meas, Q_const, R_const, adaptive=False)
akf_q, akf_NIS, akf_NEES = run_kf(q_meas, Q_pred, R_pred, adaptive=True)

# ============================================================
# ==================== 2x2 Figure (IEEE Clean) ================
# ============================================================

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.figsize": (14, 10),
    "lines.linewidth": 1.5
})

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# -------------------- (1) Joint Tracking --------------------
axs[0,0].plot(t, q_true, color='red', linestyle='-', linewidth=2.0,
              label="True")

axs[0,0].plot(t, kf_q, color='blue', linestyle='--', linewidth=1.5,
              label="Static KF")

axs[0,0].plot(t, akf_q, color='green', linestyle='-', linewidth=1.8,
              label="Adaptive LSTM-KF")

axs[0,0].set_title("Joint2 Tracking")
axs[0,0].set_xlabel("Time [s]")
axs[0,0].set_ylabel("Position [rad]")
axs[0,0].legend()
axs[0,0].grid(alpha=0.3)


# -------------------- (2) Process Noise Q(t) --------------------
axs[0,1].plot(t, Q_pred, label="Adaptive Q(t)", color="blue")
axs[0,1].axhline(Q_const, linestyle="--", color="red", label="Static Q")

axs[0,1].set_title("Process Noise Q(t)")
axs[0,1].set_xlabel("Time [s]")
axs[0,1].set_ylabel("Q")
axs[0,1].legend()
axs[0,1].grid(alpha=0.8)

# -------------------- (3) Measurement Noise R(t) --------------------
axs[1,0].plot(t, R_pred, label="Adaptive R(t)", color="blue")
axs[1,0].axhline(R_const, linestyle="--", color="red", label="Static R")

axs[1,0].set_title("Measurement Noise R(t)")
axs[1,0].set_xlabel("Time [s]")
axs[1,0].set_ylabel("R")
axs[1,0].legend()
axs[1,0].grid(alpha=0.3)

# -------------------- (4) NIS / NEES Consistency --------------------
axs[1,1].plot(t, kf_NIS, label="NIS", color="red")
axs[1,1].plot(t, akf_NEES, label="NEES", color="blue")

df = 1
lower = chi2.ppf(0.025, df)
upper = chi2.ppf(0.975, df)
axs[1,1].axhline(upper, linestyle='--', color='black', label="NIS bounds")
axs[1,1].axhline(lower, linestyle='--', color='black')

axs[1,1].set_title("NIS / NEES Consistency")
axs[1,1].set_xlabel("Time [s]")
axs[1,1].set_ylabel("Consistency")
axs[1,1].legend()
axs[1,1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT,"figure9_offline_2x2_clean.png"), dpi=300)
plt.close()

# ============================================================
print("\n>>> ALL FIGURES SAVED TO:")
print(OUT)
print("Figure 9 ready for IEEE paper!\n")

