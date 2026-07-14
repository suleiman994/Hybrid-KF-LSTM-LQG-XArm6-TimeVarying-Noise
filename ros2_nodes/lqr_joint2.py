#!/usr/bin/env python3
import numpy as np
from scipy.linalg import solve_discrete_are

dt = 0.01

A = np.array([[1, dt],
              [0, 1]])

I = 0.052     # inertia of joint2 Lite6
b = 0.05      # friction (approx)

B = np.array([[0],
              [dt / I]])    # correct physical model

Qc = np.diag([10, 1])
Rc = np.array([[0.01]])

# Solve Riccati
P = solve_discrete_are(A, B, Qc, Rc)

# LQR gain K
K = np.linalg.inv(B.T @ P @ B + Rc) @ (B.T @ P @ A)

print("\nLQR Gain K =")
print(K)

np.save("/home/user/hybrid_kf_lstm_exp/ros2_nodes/K_joint2.npy", K)
print("\nSaved → /home/user/hybrid_kf_lstm_exp/ros2_nodes/K_joint2.npy")

