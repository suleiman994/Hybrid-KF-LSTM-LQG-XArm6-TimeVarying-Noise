#!/usr/bin/env python3
import os, numpy as np, torch, torch.nn as nn, matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

DATA = os.path.expanduser('~/hybrid_kf_lstm_exp/data/lstm_joint2_QR_plus_innov.npz')
MODEL= os.path.expanduser('~/hybrid_kf_lstm_exp/models/lstm_joint2_qr_plus_innov.pt')

D = np.load(DATA); X, y = D['X'], D['y']
ckpt = torch.load(MODEL, map_location='cpu')
X_mean, X_std = ckpt['x_mean'], ckpt['x_std']
Xn = (X - X_mean)/X_std

class LSTM_QR(nn.Module):
    def __init__(self, in_dim=4, hid=128, layers=2, out_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, layers, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hid, 64), nn.ReLU(), nn.Linear(64, out_dim))
    def forward(self,x):
        o,_=self.lstm(x); o=o[:,-1,:]; return self.fc(o)

model = LSTM_QR(); model.load_state_dict(ckpt['state_dict']); model.eval()
with torch.no_grad():
    pred = model(torch.tensor(Xn, dtype=torch.float32)).numpy()

Q_t, R_t = y[:,0], y[:,1]
Q_p, R_p = pred[:,0], pred[:,1]

rmse_Q = np.sqrt(mean_squared_error(Q_t, Q_p))
rmse_R = np.sqrt(mean_squared_error(R_t, R_p))
r2_Q = r2_score(Q_t, Q_p)
r2_R = r2_score(R_t, R_p)

print(f"RMSE(Q)={rmse_Q:.6f} | R²(Q)={r2_Q:.3f}")
print(f"RMSE(R)={rmse_R:.6f} | R²(R)={r2_R:.3f}")

t = np.arange(len(Q_t))
plt.figure(figsize=(10,7))
plt.subplot(2,1,1); plt.plot(t,Q_t,label='Q true',lw=2); plt.plot(t,Q_p,label='Q pred',alpha=0.8)
plt.title(f'Q: True vs Pred (R²={r2_Q:.3f})'); plt.legend(); plt.ylabel('σ_Q')
plt.subplot(2,1,2); plt.plot(t,R_t,label='R true',lw=2); plt.plot(t,R_p,label='R pred',alpha=0.8)
plt.title(f'R: True vs Pred (R²={r2_R:.3f})'); plt.legend(); plt.ylabel('σ_R'); plt.xlabel('Sample')
plt.tight_layout(); plt.show()

