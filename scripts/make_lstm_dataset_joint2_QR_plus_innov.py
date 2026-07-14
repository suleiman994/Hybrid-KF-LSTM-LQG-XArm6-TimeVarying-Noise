#!/usr/bin/env python3
import os, numpy as np, pandas as pd, argparse

def build_sequences(df, win=50):
    # ميزات: q_true, q_noisy_Q, q_meas, innov, |innov|
    df['innov'] = df['q_meas'] - df['q_true']
    feats = ['q_true','q_noisy_Q','q_meas','innov']
    X, y = [], []
    for i in range(win, len(df)):
        seq = df[feats].iloc[i-win:i].values
        # الأهداف خام: σ_Q, σ_R
        y.append([df['sigma_Q'].iloc[i], df['sigma_R'].iloc[i]])
        X.append(seq)
    return np.array(X, np.float32), np.array(y, np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', default='~/hybrid_kf_lstm_exp/data/lstm_joint2_QR_plus_innov.npz')
    ap.add_argument('--window', type=int, default=50)
    args = ap.parse_args()

    df = pd.read_csv(os.path.expanduser(args.src))
    df = df.sort_values('time').reset_index(drop=True)
    X, y = build_sequences(df, win=args.window)
    dst = os.path.expanduser(args.dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, X=X, y=y)
    print(f"✅ Saved: {dst} | X{X.shape} y{y.shape}")

if __name__ == '__main__':
    main()

