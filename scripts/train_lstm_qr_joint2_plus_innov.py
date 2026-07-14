#!/usr/bin/env python3
import os, numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# ============================
# تحميل البيانات
# ============================
DATA = os.path.expanduser('~/hybrid_kf_lstm_exp/data/lstm_joint2_QR_plus_innov.npz')
D = np.load(DATA)
X, y = D['X'], D['y']  # X: (N,50,4) , y: (N,2)

# ============================
# Normalization
# ============================
X_mean = X.reshape(-1, X.shape[-1]).mean(0)
X_std  = X.reshape(-1, X.shape[-1]).std(0) + 1e-8
Xn = (X - X_mean) / X_std

split = int(0.8*len(Xn))
def to_t(x): return torch.tensor(x, dtype=torch.float32)
Xtr, Xva = to_t(Xn[:split]), to_t(Xn[split:])
ytr, yva = to_t(y[:split]),  to_t(y[split:])

train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)
val_loader   = DataLoader(TensorDataset(Xva, yva), batch_size=64, shuffle=False)

# ============================
# موديل الـ LSTM
# ============================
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTM_QR().to(device)

mse = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=5e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)

epochs = 120
train_loss, val_loss = [], []

# ============================
# TV regularizer (خفيف)
# ============================
def tv_loss(pred):
    if pred.shape[0] < 2:
        return pred.new_tensor(0.)
    d = pred[1:] - pred[:-1]
    return (d**2).mean()

# ============================
# Training Loop
# ============================
for ep in range(epochs):
    model.train()
    run = 0.
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        pr = model(xb)

        # Loss = MSE + 0.05 * TV
        loss = mse(pr, yb) + 0.05*(tv_loss(pr[:,0:1]) + tv_loss(pr[:,1:2]))

        opt.zero_grad()
        loss.backward()
        opt.step()
        run += loss.item()

    train_loss.append(run / len(train_loader))

    # Validation
    model.eval()
    rv = 0.
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            pr = model(xb)
            rv += mse(pr, yb).item()

    val_loss.append(rv / len(val_loader))
    sched.step()

    if (ep+1) % 10 == 0:
        print(f"Epoch {ep+1}/{epochs} | Train:{train_loss[-1]:.6e} | Val:{val_loss[-1]:.6e}")

# ============================
# حفظ الموديل
# ============================
SAVE = os.path.expanduser('~/hybrid_kf_lstm_exp/models/lstm_joint2_qr_plus_innov.pt')
os.makedirs(os.path.dirname(SAVE), exist_ok=True)
torch.save({
    'state_dict': model.state_dict(),
    'x_mean': X_mean,
    'x_std': X_std
}, SAVE)
print(f"✅ Saved model to: {SAVE}")

# ============================
# حفظ الـ losses
# ============================
LOSS_PATH = os.path.expanduser('~/hybrid_kf_lstm_exp/data/lstm_joint2_qr_plus_innov_losses.npz')
np.savez_compressed(
    LOSS_PATH,
    train_loss=np.array(train_loss, dtype=np.float32),
    val_loss=np.array(val_loss, dtype=np.float32)
)
print(f"✅ Saved losses to: {LOSS_PATH}")

# ============================
# رسم منحنى التدريب
# ============================
plt.figure(figsize=(7,4))
plt.plot(train_loss, label='Train')
plt.plot(val_loss, label='Val')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('LSTM (Q,R) with innovation + TV')
plt.tight_layout()
plt.show()

