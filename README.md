<div dir="ltr" align="left">

# Hybrid KF-LSTM-LQG for XArm6 Joint 2 under Time-Varying Noise

This repository contains the implementation, ROS 2 nodes, trained LSTM model, sample data, figures, and animation for a research project on adaptive state estimation and LQG control of the XArm6 robotic manipulator under time-varying noise.

The project proposes a hybrid Kalman Filter and LSTM estimator. The LSTM predicts adaptive process and measurement noise covariances, denoted as `Q_hat` and `R_hat`, which are injected into the Kalman Filter recursion. The resulting adaptive estimator is integrated into an LQG closed-loop control pipeline.

---
---

## 📄 Published Research Paper

This repository accompanies our peer-reviewed research article published in the **Bulletin of the Polish Academy of Sciences: Technical Sciences**.

**Title:** Adaptive State Estimation for LQG Systems using Hybrid Kalman–LSTM Filtering under Time-Varying Noise

**Authors:** Suleiman Diabat, Leszek Ambroziak, Ewa Pawluszewicz

**Journal:** Bulletin of the Polish Academy of Sciences: Technical Sciences

**Year:** 2026

**Publication Status:** Early Access

**DOI:** https://doi.org/10.24425/bpasts.2026.3067

### 📝 How to Cite

If you use this repository, its implementation, or its experimental results in your research, please cite our published paper:

```bibtex
@article{Diabat2026KalmanLSTM,
  author  = {Suleiman Diabat and Leszek Ambroziak and Ewa Pawluszewicz},
  title   = {Adaptive State Estimation for LQG Systems using Hybrid Kalman--LSTM Filtering under Time-Varying Noise},
  journal = {Bulletin of the Polish Academy of Sciences: Technical Sciences},
  year    = {2026},
  doi     = {10.24425/bpasts.2026.3067},
  url     = {https://doi.org/10.24425/bpasts.2026.3067},
  note    = {Early Access}
}
```

GitHub also provides a **Cite this repository** option through the `CITATION.cff` file.

---

## Visual Demo

![Hybrid KF-LSTM-LQG Overview](results/animations/hybrid_kf_lstm_lqg_overview.gif)

## Robot Platform

![XArm6 Robot](assets/Xarm6.png)

---

## Project Idea

Classical Kalman filtering usually assumes fixed process-noise covariance `Q` and measurement-noise covariance `R`. In robotic manipulators, these noise statistics may vary because of friction changes, actuator heating, payload effects, encoder noise, and communication delays.

This project uses an LSTM network to estimate time-varying covariance values online while keeping the Kalman Filter and LQG controller model-based.

```text
XArm6 Joint 2 measurement
        ↓
Temporal feature window
        ↓
LSTM covariance predictor
        ↓
Q_hat_k and R_hat_k
        ↓
Adaptive Kalman Filter
        ↓
Estimated position and velocity
        ↓
LQG controller
        ↓
Control input
        ↓
Closed-loop Joint 2 response
```

---

## Architecture

```mermaid
flowchart TD
    A[XArm6 Joint 2] --> B[Joint measurement z_k]
    B --> C[Temporal feature window]
    C --> D[LSTM covariance predictor]
    D --> E[Q_hat_k]
    D --> F[R_hat_k]
    E --> G[Adaptive Kalman Filter]
    F --> G
    B --> G
    G --> H[Estimated state x_hat_k]
    H --> I[LQG controller]
    I --> J[Control input u_k]
    J --> A
    G --> K[NIS and NEES analysis]
```

---

## Repository Contents

- Python scripts: `13`
- ROS 2 nodes: `14`
- Figures: `46`
- Animations: `1`
- Models: `1`
- Sample data files: `8`
- Assets: `1`

---

## Repository Structure

```text
Hybrid-KF-LSTM-LQG-XArm6-TimeVarying-Noise/
├── README.md
├── requirements.txt
├── assets/
├── data/sample/
├── models/
├── ros2_nodes/
├── scripts/
├── results/animations/
├── results/figures/
└── docs/
```

---

## ROS 2 Nodes

- `ros2_nodes/adaptive_kf_joint2_node.py`
- `ros2_nodes/analyze_lqg_joint2_ieee.py`
- `ros2_nodes/joint2_loop_action_node.py`
- `ros2_nodes/kf_static_joint2.py`
- `ros2_nodes/logger_LQG_joint.py`
- `ros2_nodes/logger_LQG_joint2.py`
- `ros2_nodes/logger_joint2_node.py`
- `ros2_nodes/lqg_joint2_node.py`
- `ros2_nodes/lqg_static_joint2.py`
- `ros2_nodes/lqr_joint2.py`
- `ros2_nodes/lstm_qr_joint2_node.py`
- `ros2_nodes/noise_joint2_timevarying_node.py`
- `ros2_nodes/q_true_joint2.py`
- `ros2_nodes/sage_husa_baseline.py`

---

## Python Scripts

- `scripts/build_readme_simple.py`
- `scripts/check_frequency.py`
- `scripts/con_P_P.py`
- `scripts/eval_lstm_qr_joint2.py`
- `scripts/eval_lstm_qr_plus_innov.py`
- `scripts/kf_offline_eval_joint2_full.py`
- `scripts/make_all_figs_joint2_qr.py`
- `scripts/make_github_animation.py`
- `scripts/make_lstm_dataset_joint2_QR_plus_innov.py`
- `scripts/merge_figures.py`
- `scripts/plot_lstm_dataset_QR_preview.py`
- `scripts/record_joint2_simple.py`
- `scripts/train_lstm_qr_joint2_plus_innov.py`

---

## Trained Model

- `models/lstm_joint2_qr_plus_innov.pt`

---

## Sample Data

- `data/sample/joint2_slow.csv`
- `data/sample/joint2_slow_QRnoise_20lvl.csv`
- `data/sample/live_log_joint2.csv`
- `data/sample/live_lqg_joint2.csv`
- `data/sample/lstm_joint2_QR_plus_innov.npz`
- `data/sample/lstm_joint2_qr_plus_innov_losses.npz`
- `data/sample/square_QR_new.npz`
- `data/sample/square_generated.csv`

---

## Main Evaluation Metrics

The main evaluation metrics are:

- RMSE: estimation and tracking accuracy
- NIS: measurement-space statistical consistency
- NEES: state-space statistical consistency
- Covariance adaptation: behavior of `Q_hat` and `R_hat`
- Control input: LQG command behavior under adaptive estimation

```text
NIS_k = nu_k^T S_k^{-1} nu_k
NEES_k = e_k^T P_k^{-1} e_k
```

---

## How to Run

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the LSTM covariance model:

```bash
python scripts/train_lstm_qr_joint2_plus_innov.py
```

Evaluate the LSTM covariance predictor:

```bash
python scripts/eval_lstm_qr_plus_innov.py
```

Run offline Kalman filtering evaluation:

```bash
python scripts/kf_offline_eval_joint2_full.py
```

Generate figures:

```bash
python scripts/make_all_figs_joint2_qr.py
```

Generate the GitHub animation:

```bash
python scripts/make_github_animation.py
```

---

## Figures Gallery

## Figure Group: `analysis`

### Figure16 KDE QR

![Figure16 KDE QR](results/figures/analysis/Figure16_KDE_QR.png)

### NEES

![NEES](results/figures/analysis/NEES.png)

### NIS

![NIS](results/figures/analysis/NIS.png)

### Q

![Q](results/figures/analysis/Q.png)

### Q KDE

![Q KDE](results/figures/analysis/Q_KDE.png)

### Q true vs pred

![Q true vs pred](results/figures/analysis/Q_true_vs_pred.png)

### R

![R](results/figures/analysis/R.png)

### R KDE

![R KDE](results/figures/analysis/R_KDE.png)

### R true vs pred

![R true vs pred](results/figures/analysis/R_true_vs_pred.png)

### control

![control](results/figures/analysis/control.png)

### errors

![errors](results/figures/analysis/errors.png)

### fig10 R true vs pred

![fig10 R true vs pred](results/figures/analysis/fig10_R_true_vs_pred.png)

### fig11 scatter QR

![fig11 scatter QR](results/figures/analysis/fig11_scatter_QR.png)

### fig1 q true

![fig1 q true](results/figures/analysis/fig1_q_true.png)

### fig2 noise schedule QR

![fig2 noise schedule QR](results/figures/analysis/fig2_noise_schedule_QR.png)

### fig3 q true vs q noisyQ

![fig3 q true vs q noisyQ](results/figures/analysis/fig3_q_true_vs_q_noisyQ.png)

### fig4 q true vs q meas

![fig4 q true vs q meas](results/figures/analysis/fig4_q_true_vs_q_meas.png)

### fig5 innovation

![fig5 innovation](results/figures/analysis/fig5_innovation.png)

### fig6 hist sigma QR

![fig6 hist sigma QR](results/figures/analysis/fig6_hist_sigma_QR.png)

### fig7 sample window

![fig7 sample window](results/figures/analysis/fig7_sample_window.png)

### fig8 training curve

![fig8 training curve](results/figures/analysis/fig8_training_curve.png)

### fig9 Q true vs pred

![fig9 Q true vs pred](results/figures/analysis/fig9_Q_true_vs_pred.png)

### innovation

![innovation](results/figures/analysis/innovation.png)

### noise schedule QR

![noise schedule QR](results/figures/analysis/noise_schedule_QR.png)

### q true

![q true](results/figures/analysis/q_true.png)

### q true vs q meas

![q true vs q meas](results/figures/analysis/q_true_vs_q_meas.png)

### q true vs q noisyQ

![q true vs q noisyQ](results/figures/analysis/q_true_vs_q_noisyQ.png)

### sample window

![sample window](results/figures/analysis/sample_window.png)

### stability

![stability](results/figures/analysis/stability.png)

### tracking

![tracking](results/figures/analysis/tracking.png)

### training curve

![training curve](results/figures/analysis/training_curve.png)

## Figure Group: `plots`

### Figure 1

![Figure 1](results/figures/plots/Figure_1.png)

### Figure 2

![Figure 2](results/figures/plots/Figure_2.png)

### Figure 3

![Figure 3](results/figures/plots/Figure_3.png)

### Figure 4

![Figure 4](results/figures/plots/Figure_4.png)

### Figure 5

![Figure 5](results/figures/plots/Figure_5.png)

### Figure 6

![Figure 6](results/figures/plots/Figure_6.png)

### Figure 7

![Figure 7](results/figures/plots/Figure_7.png)

### Figure 88

![Figure 88](results/figures/plots/Figure_88.png)

### IEEE FIG 2x2

![IEEE FIG 2x2](results/figures/plots/IEEE_FIG_2x2.png)

### NEES

![NEES](results/figures/plots/NEES.png)

### NIS

![NIS](results/figures/plots/NIS.png)

### Q pred

![Q pred](results/figures/plots/Q_pred.png)

### R pred

![R pred](results/figures/plots/R_pred.png)

### figure9 offline 2x2 clean

![figure9 offline 2x2 clean](results/figures/plots/figure9_offline_2x2_clean.png)

### joint2 signals

![joint2 signals](results/figures/plots/joint2_signals.png)

---

## Notes

This repository is prepared as a clean research artifact. It excludes ROS 2 build folders, install folders, logs, virtual environments, cache folders, and unnecessary temporary files.

---




</div>
