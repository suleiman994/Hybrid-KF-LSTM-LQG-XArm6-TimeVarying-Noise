from PIL import Image, ImageOps, ImageDraw
from pathlib import Path

root = Path(__file__).resolve().parents[1]

candidate_dirs = [
    root / "results/figures/paper",
    root / "results/figures/plots",
    root / "results/figures/analysis",
    root / "results/figures/square_experiment",
]

images = []
for d in candidate_dirs:
    if d.exists():
        images += sorted(list(d.glob("*.png")))

# Prefer meaningful figures first
priority_names = [
    "Figure_1.png",
    "Figure_2.png",
    "Figure_3.png",
    "Figure_4.png",
    "Figure_5.png",
    "Figure_6.png",
    "Figure_7.png",
    "Figure_88.png",
    "NEES.png",
    "NIS.png",
    "Q_pred.png",
    "R_pred.png",
    "IEEE_FIG_2x2.png",
    "joint2_signals.png",
]

ordered = []
for name in priority_names:
    for p in images:
        if p.name == name and p not in ordered:
            ordered.append(p)

for p in images:
    if p not in ordered:
        ordered.append(p)

ordered = ordered[:18]

out_dir = root / "results/animations"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "hybrid_kf_lstm_lqg_overview.gif"

frames = []
W, H = 1100, 700

for idx, path in enumerate(ordered, start=1):
    img = Image.open(path).convert("RGB")
    img = ImageOps.contain(img, (W, H - 80))
    canvas = Image.new("RGB", (W, H), "white")
    x = (W - img.width) // 2
    y = 55
    canvas.paste(img, (x, y))

    draw = ImageDraw.Draw(canvas)
    title = f"Hybrid KF-LSTM-LQG XArm6 | {idx}/{len(ordered)} | {path.name}"
    draw.text((30, 20), title, fill="black")
    draw.text((30, H - 35), "Adaptive covariance prediction + Kalman filtering + LQG control", fill="black")

    frames.append(canvas)

if not frames:
    raise RuntimeError("No PNG figures found to create animation.")

frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=1200,
    loop=0,
)

print(f"Saved animation: {out_path}")
