#!/usr/bin/env python3
import os, numpy as np, matplotlib.pyplot as plt

PATH = os.path.expanduser('~/hybrid_kf_lstm_exp/data/lstm_joint2_QR_20lvl.npz')
data = np.load(PATH)
X, y = data['X'], data['y']

# نأخذ عينة وسطية كمثال
idx = X.shape[0] // 2
window = X[idx]  # شكلها (20,3)
logQ, logR = y[idx]

t = np.arange(window.shape[0])

plt.figure(figsize=(10,8))

# (1) q_true, q_noisy_Q, q_meas
plt.subplot(3,1,1)
plt.plot(t, window[:,0], label='q_true', linewidth=2)
plt.plot(t, window[:,1], label='q_noisy_Q', alpha=0.8)
plt.plot(t, window[:,2], label='q_meas', alpha=0.7)
plt.legend(loc='upper right')
plt.ylabel('Value (rad)')
plt.title('One training window (sequence of 20 samples)')

# (2) log(Q) , log(R) الهدف
plt.subplot(3,1,2)
plt.bar(['log(Q)', 'log(R)'], [logQ, logR], color=['blue','red'])
plt.ylabel('Target values')
plt.title('Targets for this sequence')

# (3) توزيع log(Q) و log(R) لكل الداتا
plt.subplot(3,1,3)
plt.hist(y[:,0], bins=30, alpha=0.6, label='log(Q)', color='blue')
plt.hist(y[:,1], bins=30, alpha=0.6, label='log(R)', color='red')
plt.xlabel('Value')
plt.ylabel('Count')
plt.title('Distribution of log(Q) and log(R) in dataset')
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()

