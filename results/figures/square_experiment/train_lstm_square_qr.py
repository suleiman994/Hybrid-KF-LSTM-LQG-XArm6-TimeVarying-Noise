#!/usr/bin/env python3
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

DATA = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/square_strong_QR.npz"
)
D = np.load(DATA)
X = D["X"]     # (N,50,6)
Y = D["y"]     # (N,2)

# ======================================
# NORMALIZE INPUT
# ======================================
Xm = X.reshape(-1,6).mean(0)
Xs = X.reshape(-1,6).std(0) + 1e-8
Xn = (X - Xm) / Xs

# Split
N = len(X)
i80 = int(0.8*N)

Xtr = torch.tensor(Xn[:i80], dtype=torch.float32)
Ytr = torch.tensor(Y[:i80], dtype=torch.float32)
Xva = torch.tensor(Xn[i80:], dtype=torch.float32)
Yva = torch.tensor(Y[i80:], dtype=torch.float32)

tr_loader = DataLoader(TensorDataset(Xtr,Ytr), batch_size=64, shuffle=True)
va_loader = DataLoader(TensorDataset(Xva,Yva), batch_size=64)

# ======================================
# MODEL
# ======================================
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
        h,_ = self.lstm(x)
        return self.fc(h[:,-1,:])

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTM_QR().to(device)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
mse = nn.MSELoss()
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

# ======================================
# TRAIN LOOP
# ======================================
TL=[]; VL=[]
epochs = 120

def tv_loss(v):
    if len(v)<=1: return 0
    d=v[1:]-v[:-1]
    return (d**2).mean()

for ep in range(epochs):
    model.train()
    tacc=0
    for xb,yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        pr = model(xb)
        loss = mse(pr,yb) + 0.05*(tv_loss(pr[:,0]) + tv_loss(pr[:,1]))
        opt.zero_grad(); loss.backward(); opt.step()
        tacc += loss.item()
    TL.append(tacc/len(tr_loader))

    model.eval()
    vacc=0
    with torch.no_grad():
        for xb,yb in va_loader:
            xb,yb = xb.to(device), yb.to(device)
            pr=model(xb)
            vacc+=mse(pr,yb).item()
    VL.append(vacc/len(va_loader))
    sched.step()
    if (ep+1)%10==0:
        print(ep+1, TL[-1], VL[-1])

# ======================================
# SAVE MODEL
# ======================================
SAVE = os.path.expanduser(
    "~/hybrid_kf_lstm_exp/square_experiment/lstm_square.pt"
)
torch.save({"state":model.state_dict(),"Xm":Xm,"Xs":Xs}, SAVE)
print("Saved model →", SAVE)

