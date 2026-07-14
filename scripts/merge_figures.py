from PIL import Image
import os

# ========= PATHS =========
INPUT_DIR = "hybrid_kf_lstm_exp/figures_joint2_qr"
OUTPUT_DIR = "hybrid_kf_lstm_exp/FIGURE_JOURNAL"
os.makedirs(OUTPUT_DIR, exist_ok=True)

files = [
    "Q_true_vs_pred.png",
    "R_true_vs_pred.png",
    
]

images = [Image.open(os.path.join(INPUT_DIR, f)).convert("RGB") for f in files]

# ========= توحيد المقاس =========
W, H = images[0].size
images = [img.resize((W, H)) for img in images]

# ========= GRID 2×3 =========
cols = 1
rows = 2

canvas = Image.new("RGB", (cols * W, rows * H), "white")

for i, img in enumerate(images):
    x = (i % cols) * W
    y = (i // cols) * H
    canvas.paste(img, (x, y))

# ========= SAVE =========
out_path = os.path.join(OUTPUT_DIR, "joint2_merged_fig.pdf")
canvas.save(out_path)

print("✅ Saved:", out_path)

