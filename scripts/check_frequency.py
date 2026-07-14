#!/usr/bin/env python3
import pandas as pd
import numpy as np
import os, sys

if len(sys.argv) < 2:
    print("Usage: python3 check_frequency.py <csv_file>")
    sys.exit(0)

path = os.path.expanduser(sys.argv[1])
df = pd.read_csv(path)

# احسب الفروقات الزمنية
dt = np.diff(df['time'])
dt = dt[dt > 0]  # تخلص من أي قيم صفرية أو سالبة
mean_dt = np.mean(dt)
freq = 1.0 / mean_dt

print(f"📊 File: {os.path.basename(path)}")
print(f"Average Δt = {mean_dt:.6f} s")
print(f"Estimated sampling frequency ≈ {freq:.2f} Hz")

