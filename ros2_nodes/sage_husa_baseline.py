import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1) Load CSV
# ==================================================
df = pd.read_csv("~/hybrid_kf_lstm_exp/data/live_lqg_joint2.csv")

t = df["t"].values
q_true = df["q_true"].values
q_meas = df["q_meas"].values

# compute dt from timestamps
dt = np.diff(t)  # length = N-1

# ==================================================
# 2) Two-state KF Model (q, dq)
# ==================================================
def sage_husa_filter(q_meas, dt):
    N = len(q_meas)

    # state: x = [q, dq]
    x = np.array([q_meas[0], 0.0])   # initial guess
    P = np.eye(2) * 1e-3

    # Matrices (will update A according to dt)
    H = np.array([[1.0, 0.0]])

    # Initial noise
    Q = 1e-4 * np.eye(2)
    R = 1e-3

    q_est = []
    dq_est = []

    alpha = 0.98   # forgetting factor for Sage-Husa

    for k in range(1, N):
        dtk = dt[k-1]

        # State matrix
        A = np.array([[1.0, dtk],
                      [0.0, 1.0]])

        # Predict
        x = A @ x
        P = A @ P @ A.T + Q

        # Innovation
        e = q_meas[k] - (H @ x)

        # Adaptive R update (Sage-Husa)
        R = alpha * R + (1 - alpha) * (e**2 + H @ P @ H.T)

        # Update
        S = H @ P @ H.T + R
        K = P @ H.T / S

        x = x + K.flatten() * e
        P = (np.eye(2) - K @ H) @ P

        q_est.append(x[0])
        dq_est.append(x[1])

    return np.array(q_est), np.array(dq_est)
    

# ==================================================
# 3) Run Sage-Husa
# ==================================================
q_sage, dq_sage = sage_husa_filter(q_meas, dt)

# Match lengths with q_true (they differ by one)
q_true_trim = q_true[1:]

# ==================================================
# 4) Compute RMSE
# ==================================================
RMSE_sage = np.sqrt(np.mean((q_sage - q_true_trim)**2))

print("========== Sage-Husa Baseline ==========")
print(f"RMSE Sage-Husa: {RMSE_sage}")

# ==================================================
# 5) Optional plot
# ==================================================
plt.figure(figsize=(10,4))
plt.plot(q_true_trim, label="True")
plt.plot(q_meas[1:], label="Measured")
plt.plot(q_sage, label="Sage-Husa")
plt.legend()
plt.title("Sage-Husa Baseline vs True Joint Angle")
plt.xlabel("Samples")
plt.ylabel("q (rad)")
plt.grid()
plt.tight_layout()
plt.show()

