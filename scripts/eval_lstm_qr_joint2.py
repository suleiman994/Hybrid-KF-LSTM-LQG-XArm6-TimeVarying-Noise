#!/usr/bin/env python3
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# ======== تحميل الداتا =========
DATA_PATH = os.path.expanduser('~/hybrid_kf_lstm_exp/data/lstm_joint2_QR_20lvl.npz')
MODEL_PATH = os.path.expanduser('~/hybrid_kf_lstm_exp/models/lstm_joint2_qr.pt')
data = np.load(DATA_PATH)
X, y = data['X'], data['y']

# ======== نفس موديل التدريب =========
class LSTM_QR(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, num_layers=2, output_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

# ======== تحميل النموذج =========
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTM_QR().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ======== التنبؤ =========
X_torch = torch.tensor(X, dtype=torch.float32).to(device)
with torch.no_grad():
    y_pred = model(X_torch).cpu().numpy()

# ======== تحويل من log إلى القيم الأصلية =========
Q_true = np.exp(y[:,0])**0.5
R_true = np.exp(y[:,1])**0.5
Q_pred = np.exp(y_pred[:,0])**0.5
R_pred = np.exp(y_pred[:,1])**0.5

# ======== حساب RMSE =========
rmse_Q = np.sqrt(mean_squared_error(Q_true, Q_pred))
rmse_R = np.sqrt(mean_squared_error(R_true, R_pred))
print(f"✅ RMSE(Q): {rmse_Q:.6f}")
print(f"✅ RMSE(R): {rmse_R:.6f}")

# ======== الرسم =========
t = np.arange(len(Q_true))

plt.figure(figsize=(10,7))
plt.subplot(2,1,1)
plt.plot(t, Q_true, label='Q true', linewidth=2)
plt.plot(t, Q_pred, label='Q pred', alpha=0.7)
plt.ylabel('Process Noise σ_Q')
plt.legend()
plt.title('Q: True vs Predicted')

plt.subplot(2,1,2)
plt.plot(t, R_true, label='R true', linewidth=2)
plt.plot(t, R_pred, label='R pred', alpha=0.7)
plt.ylabel('Measurement Noise σ_R')
plt.xlabel('Sample index')
plt.legend()
plt.title('R: True vs Predicted')

plt.tight_layout()
plt.show()

