#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
from scipy.stats import gaussian_kde

# ============================================================
# Load data
# ============================================================
PATH = os.path.expanduser("~/hybrid_kf_lstm_exp/data/live_lqg_joint2.csv")
df   = pd.read_csv(PATH)

t = df["t"].values
q_true   = df["q_true"].values
q_meas   = df["q_meas"].values
q_static = df["q_est_static"].values
q_adapt  = df["q_est_adapt"].values
u        = df["u"].values
Qp       = df["Q_pred"].values
Rp       = df["R_pred"].values
NEES_s   = df["NEES_static"].values
NIS_s    = df["NIS_static"].values
NEES_a   = df["NEES_adapt"].values
NIS_a    = df["NIS_adapt"].values
q_ref    = df["q_ref"].values

# ============================================================
# RMSE
# ============================================================
rmse = lambda a,b: np.sqrt(np.mean((a-b)**2))

rmse_meas   = rmse(q_true, q_meas)
rmse_static = rmse(q_true, q_static)
rmse_adapt  = rmse(q_true, q_adapt)

# ============================================================
# STATIC KF FIXED Q,R
# ============================================================
Q_static = np.mean(Qp)     # static KF Q
R_static = np.mean(Rp)     # static KF R

# ============================================================
# Optimal control J = sum(xᵀQx + uᵀRu)
# ============================================================
Q_lqr = np.diag([10,1])
R_lqr = 0.01

err_q  = q_true - q_adapt
err_dq = np.gradient(q_adapt, t)

J_cost = np.sum(
    err_q**2 * Q_lqr[0,0] +
    err_dq**2 * Q_lqr[1,1] +
    u**2 * R_lqr
)

# ============================================================
# LQG Stability
# ============================================================
dt = 0.01
A = np.array([[1, dt],
              [0, 1]])
I = 0.052
B = np.array([[0],
              [dt/I]])

K = np.load("/home/user/hybrid_kf_lstm_exp/ros2_nodes/K_joint2.npy").reshape(1,2)
Acl = A - B @ K
eigvals = np.linalg.eigvals(Acl)

# ============================================================
# Chi-square bounds
# ============================================================
nis_lo, nis_hi = chi2.ppf([0.025, 0.975], df=1)
nees_lo, nees_hi = chi2.ppf([0.025, 0.975], df=1)

# ============================================================
OUT = os.path.expanduser("~/hybrid_kf_lstm_exp/analysis_figs/")
os.makedirs(OUT, exist_ok=True)

# ============================================================
# 1) Tracking
# ============================================================
plt.figure(figsize=(10,5))
plt.plot(t,q_true,'k',label="True")
plt.plot(t,q_static,'b',alpha=0.7,label="Static KF")
plt.plot(t,q_adapt,'g',label="Adaptive KF")
plt.legend();plt.grid()
plt.title("Tracking Performance")
plt.xlabel("t (s)"); plt.ylabel("q (rad)")
plt.savefig(OUT+"tracking.png",dpi=300)

# ============================================================
# 2) Static vs Adaptive Error
# ============================================================
plt.figure(figsize=(10,5))
plt.plot(t, np.abs(q_true-q_static), 'b', label="Static KF error")
plt.plot(t, np.abs(q_true-q_adapt), 'g', label="Adaptive KF error")
plt.legend(); plt.grid()
plt.xlabel("t (s)"); plt.ylabel("|error|")
plt.title("Absolute Error (Static vs Adaptive)")
plt.savefig(OUT+"errors.png", dpi=300)

# ============================================================
# 3) Control input
# ============================================================
plt.figure(figsize=(10,5))
plt.plot(t,u,'r')
plt.grid(); plt.title("Control Input u(t)")
plt.xlabel("t (s)"); plt.ylabel("Torque (Nm)")
plt.savefig(OUT+"control.png",dpi=300)

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14
})

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.figsize": (14, 6),
    "lines.linewidth": 2
})
# ------------------------------------------------------
#  KDE Function (unchanged)
# ------------------------------------------------------
def plot_kde(ax, data, color, label, static_value=None):
    kde = gaussian_kde(data)
    xs = np.linspace(min(data), max(data), 300)
    ax.plot(xs, kde(xs), color=color, linewidth=2, label=label)

    if static_value is not None:
        ax.axvline(static_value, color='black', linestyle='--', linewidth=2,
                   label="Static value")

    ax.grid(alpha=0.3)
    ax.legend()


# ------------------------------------------------------
#  FIGURE – KDE for Q ONLY
# ------------------------------------------------------
plt.figure(figsize=(10,6))
ax = plt.gca()
ax.set_title("Q Distribution (KDE)")
plot_kde(ax, Qp, color='green', label="Adaptive Q", static_value=Q_static)
ax.set_xlabel("Q value")
ax.set_ylabel("Density")

plt.tight_layout()
plt.savefig(OUT + "Q_KDE.png", dpi=300)
plt.close()


# ------------------------------------------------------
#  FIGURE – KDE for R ONLY
# ------------------------------------------------------
plt.figure(figsize=(10,6))
ax = plt.gca()
ax.set_title("R Distribution (KDE)")
plot_kde(ax, Rp, color='blue', label="Adaptive R", static_value=R_static)
ax.set_xlabel("R value")
ax.set_ylabel("Density")

plt.tight_layout()
plt.savefig(OUT + "R_KDE.png", dpi=300)
plt.close()

# ============================================================
# 6) NIS (Improved)
# ============================================================
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "lines.linewidth": 2
})

# ========================= Improved NIS with dual-axis ============================
plt.figure(figsize=(12,6))

# المحور الأساسي لعرض NIS (zoomed)
ax1 = plt.gca()

# Static KF 
ax1.plot(t, NIS_s, color='green', linestyle='--', linewidth=2.0, label="Static KF")

# Adaptive KF 
ax1.plot(t, NIS_a, color='blue', linestyle='-', linewidth=2.0, label="Adaptive KF")

# Zoom: ركّز فقط على منطقة 0 → 0.5
ax1.set_ylim([0, 0.5])
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("NIS")
ax1.set_title("NIS Consistency ", pad=15)
ax1.grid(alpha=0.3)

# المحور الثاني لرسم الـ bounds فقط
ax2 = ax1.twinx()

ax2.hlines([nis_lo, nis_hi], t[0], t[-1], colors='red',
           linestyles='--', linewidth=2.0, label='95% bounds')

# حدود المحور الثاني فقط لغرض رسم الخط
ax2.set_ylim([0, 6])
ax2.set_ylabel("NIS Bounds")

# legend مشترك
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, frameon=True, loc="center right")

plt.tight_layout()
plt.savefig(OUT + "NIS.png", dpi=350)
plt.close()

# ============================================================
# 7) NEES (Improved with Dual Axis + Zoom)
# ============================================================

plt.figure(figsize=(12,6))

# المحور الأساسي (NEES الحقيقية)
ax1 = plt.gca()

# Static KF
ax1.plot(t, NEES_s, color='green', linestyle='--', linewidth=2.0, label="Static KF")

# Adaptive KF
ax1.plot(t, NEES_a, color='blue', linestyle='-', linewidth=2.0, label="Adaptive KF")

# Zoom: ركّز على القيم الصغيرة للـ NEES
ax1.set_ylim([0, 0.5])
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("NEES")
ax1.set_title("NEES Consistency", pad=15)
ax1.grid(alpha=0.3)

# المحور الثاني لرسم الـ bounds فقط
ax2 = ax1.twinx()
ax2.hlines(nees_lo, t[0], t[-1], colors='red', linestyles='--', linewidth=2.0)
ax2.hlines(nees_hi, t[0], t[-1], colors='red', linestyles='--', linewidth=2.0, label="95% bounds")

# محور الـ bounds
ax2.set_ylim([0, 6])
ax2.set_ylabel("NEES Bounds")

# legend مشترك
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, frameon=True, loc="center right")

plt.tight_layout()
plt.savefig(OUT + "NEES.png", dpi=350)
plt.close()

# ============================================================
# Stability Plot
# ============================================================
plt.figure(figsize=(6,6))
circle = plt.Circle((0,0), 1, fill=False, linestyle='--', color='gray', linewidth=2)
ax = plt.gca()
ax.add_patch(circle)

plt.scatter(eigvals.real, eigvals.imag, s=120, color='red', label="Closed-loop eigenvalues")
plt.axhline(0,color='black')
plt.axvline(0,color='black')
plt.xlim([-1.2,1.2]); plt.ylim([-1.2,1.2])
plt.grid(); plt.legend()
plt.title("Closed-Loop Stability (Eigenvalue Location)")
plt.savefig(OUT+"stability.png", dpi=300)

# ============================================================
# Save text summary
# ============================================================
with open(OUT+"IEEE_summary.txt","w") as f:
    f.write("========== IEEE SUMMARY ==========\n")
    f.write(f"RMSE(meas)          : {rmse_meas:.6f}\n")
    f.write(f"RMSE(static KF)     : {rmse_static:.6f}\n")
    f.write(f"RMSE(adaptive KF)   : {rmse_adapt:.6f}\n")
    f.write(f"Mean NIS static     : {np.mean(NIS_s):.6f}\n")
    f.write(f"Mean NIS adaptive   : {np.mean(NIS_a):.6f}\n")
    f.write(f"Mean NEES static    : {np.mean(NEES_s):.6f}\n")
    f.write(f"Mean NEES adaptive  : {np.mean(NEES_a):.6f}\n")
    f.write(f"\nLQR cost J          : {J_cost:.6f}\n")
    f.write("\n-- LQR Closed-loop Eigenvalues --\n")
    for l in eigvals:
        f.write(f"{l}\n")
    f.write("=================================\n")

print("\n🔥 DONE — ALL IEEE FIGURES + METRICS GENERATED.")
print("🔥 Stability eigenvalues:", eigvals)
print("🔥 Results saved to:", OUT)

