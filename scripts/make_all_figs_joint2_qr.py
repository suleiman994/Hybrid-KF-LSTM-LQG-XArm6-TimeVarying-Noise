#!/usr/bin/env python3
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn

BASE = os.path.expanduser('~/hybrid_kf_lstm_exp')
CSV_QR = os.path.join(BASE, 'data/joint2_slow_QRnoise_20lvl.csv')
NPZ_DS = os.path.join(BASE, 'data/lstm_joint2_QR_plus_innov.npz')
NPZ_LOSS = os.path.join(BASE, 'data/lstm_joint2_qr_plus_innov_losses.npz')
CKPT = os.path.join(BASE, 'models/lstm_joint2_qr_plus_innov.pt')
FIGDIR = os.path.join(BASE, 'figures_joint2_qr')
os.makedirs(FIGDIR, exist_ok=True)

# ---------- load CSV ----------
df = pd.read_csv(CSV_QR)
t = df['time'].values - df['time'].iloc[0]
q_true = df['q_true'].values
q_noisy_Q = df['q_noisy_Q'].values
q_meas = df['q_meas'].values
sigma_Q = df['sigma_Q'].values
sigma_R = df['sigma_R'].values
innov = q_meas - q_true

# ---------- fig1: raw q_true ----------
plt.figure(figsize=(8,4))
plt.plot(t, q_true)
plt.xlabel('Time [s]')
plt.ylabel('q_true [rad]')
plt.title('Ground-truth joint2 trajectory ')
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'q_true.png'), dpi=300)
plt.close()

# ---------- fig2: noise schedule Q,R ----------
plt.figure(figsize=(8,5))
plt.plot(t, sigma_Q, label=r'$\sigma_Q$')
plt.plot(t, sigma_R, label=r'$\sigma_R$')
plt.xlabel('Time [s]')
plt.ylabel('Noise std')
plt.title('Time-varying process/measurement noise (20 levels)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'noise_schedule_QR.png'), dpi=300)
plt.close()

# ---------- fig3: q_true vs q_noisy_Q ----------
plt.figure(figsize=(8,4))
plt.plot(t, q_true, label='q_true', linewidth=2)
plt.plot(t, q_noisy_Q, label='q_noisy_Q (process noise)', alpha=0.8)
plt.xlabel('Time [s]')
plt.ylabel('Position [rad]')
plt.title('Effect of process noise Q on joint position')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'q_true_vs_q_noisyQ.png'), dpi=300)
plt.close()

# ---------- fig4: q_true vs q_meas ----------
plt.figure(figsize=(8,4))
plt.plot(t, q_true, label='q_true', linewidth=2)
plt.plot(t, q_meas, label='q_meas (with Q & R)', alpha=0.8)
plt.xlabel('Time [s]')
plt.ylabel('Position [rad]')
plt.title(' Effect of measurement noise R on joint position')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'q_true_vs_q_meas.png'), dpi=300)
plt.close()

# ---------- fig5: innovation ----------
plt.figure(figsize=(8,4))
plt.plot(t, innov)
plt.xlabel('Time [s]')
plt.ylabel('Innovation [rad]')
plt.title('Innovation signal (q_meas - q_true)')
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'innovation.png'), dpi=300)
plt.close()

# ---------- fig6: histogram Q,R ----------
plt.figure(figsize=(8,4))
plt.hist(sigma_Q, bins=20, alpha=0.7, label=r'$\sigma_Q$')
plt.hist(sigma_R, bins=20, alpha=0.7, label=r'$\sigma_R$')
plt.xlabel('Noise std')
plt.ylabel('Count')
plt.title(' Distribution of process and measurement noise levels')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'fig6_hist_sigma_QR.png'), dpi=300)
plt.close()

# ---------- fig7: sample window (50×4) ----------
ds = np.load(NPZ_DS)
X, y = ds['X'], ds['y']         # X: (N,50,4) features=[q_true,q_noisy_Q,q_meas,innov]
idx = X.shape[0] // 2
win = X[idx]   # (50,4)
tt = np.arange(win.shape[0])

plt.figure(figsize=(8,5))
plt.plot(tt, win[:,0], label='q_true')
plt.plot(tt, win[:,1], label='q_noisy_Q')
plt.plot(tt, win[:,2], label='q_meas')
plt.plot(tt, win[:,3], label='innovation')
plt.xlabel('Step within window')
plt.ylabel('Value [rad]')
plt.title(' Example input window to LSTM (50×4)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'sample_window.png'), dpi=300)
plt.close()

# ---------- fig8: training curve ----------
loss = np.load(NPZ_LOSS)
train_loss = loss['train_loss']
val_loss = loss['val_loss']

plt.figure(figsize=(8,4))
plt.plot(train_loss, label='Train')
plt.plot(val_loss, label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MSE loss')
plt.title('LSTM training and validation loss')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'training_curve.png'), dpi=300)
plt.close()

# ---------- load model for figs 9–11 ----------
class LSTM_QR(nn.Module):
    def __init__(self, in_dim=4, hid=128, layers=2, out_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hid, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim)
        )
    def forward(self, x):
        o,_ = self.lstm(x)
        o = o[:, -1, :]
        return self.fc(o)

ckpt = torch.load(CKPT, map_location='cpu')
model = LSTM_QR()
model.load_state_dict(ckpt['state_dict'])
model.eval()
X_mean, X_std = ckpt['x_mean'], ckpt['x_std']
Xn = (X - X_mean) / X_std

with torch.no_grad():
    preds = model(torch.tensor(Xn, dtype=torch.float32)).numpy()

Q_true = y[:,0]
R_true = y[:,1]
Q_pred = preds[:,0]
R_pred = preds[:,1]
t_idx = np.arange(len(Q_true))

# ---------- fig9: Q true vs pred ----------
from sklearn.metrics import r2_score, mean_squared_error
r2_Q = r2_score(Q_true, Q_pred)
r2_R = r2_score(R_true, R_pred)

plt.figure(figsize=(9,4))
plt.plot(t_idx, Q_true, label='Q true', linewidth=2)
plt.plot(t_idx, Q_pred, label='Q pred', alpha=0.8)
plt.xlabel('Sample')
plt.ylabel('σ_Q')
plt.title(f' Q: true vs predicted (R²={r2_Q:.3f})')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'Q_true_vs_pred.png'), dpi=300)
plt.close()

# ---------- fig10: R true vs pred ----------
plt.figure(figsize=(9,4))
plt.plot(t_idx, R_true, label='R true', linewidth=2)
plt.plot(t_idx, R_pred, label='R pred', alpha=0.8)
plt.xlabel('Sample')
plt.ylabel('σ_R')
plt.title(f' R: true vs predicted (R²={r2_R:.3f})')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'R_true_vs_pred.png'), dpi=300)
plt.close()

# ---------- fig11: scatter Q,R ----------
plt.figure(figsize=(9,4))
plt.subplot(1,2,1)
plt.scatter(Q_true, Q_pred, alpha=0.5, s=10)
plt.plot([Q_true.min(), Q_true.max()],
         [Q_true.min(), Q_true.max()],
         'k--', linewidth=1)
plt.xlabel('Q true'); plt.ylabel('Q pred')
plt.title('Fig11a – Q scatter')

plt.subplot(1,2,2)
plt.scatter(R_true, R_pred, alpha=0.5, s=10, color='orange')
plt.plot([R_true.min(), R_true.max()],
         [R_true.min(), R_true.max()],
         'k--', linewidth=1)
plt.xlabel('R true'); plt.ylabel('R pred')
plt.title('Fig11b – R scatter')

plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'fig11_scatter_QR.png'), dpi=300)
plt.close()

print(f"✅ All figures saved in: {FIGDIR}")

