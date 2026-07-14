from PIL import Image
import os

# ===== المسارات =====
INPUT_DIR  = "hybrid_kf_lstm_exp/analysis_figs"
OUTPUT_DIR = "hybrid_kf_lstm_exp/FIGURE_JOURNAL"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== الصور اللي بدك تحوّلها فقط =====
images_to_convert = [
    "Figure16_KDE_QR.png",
   
]

for fname in images_to_convert:
    img_path = os.path.join(INPUT_DIR, fname)
    img = Image.open(img_path)

    # لو فيها شفافية
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    out_pdf = os.path.join(OUTPUT_DIR, fname.replace(".png", ".pdf"))
    img.save(out_pdf, "PDF", resolution=600)

    print("✅ Converted:", fname, "→", out_pdf)

