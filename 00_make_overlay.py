import cv2
import numpy as np
from pathlib import Path

ROOT = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/C_Manuscripts/2026_Nextphen_PrediMix/Figures/SupplementaryFigure1/img")

mask_dir = ROOT / "msk"
pred_dir = ROOT / "pred"
pred_bm_dir = ROOT / "pred_bm"

output_dir = ROOT / "overlays"
output_dir.mkdir(parents=True, exist_ok=True)

alpha = 0.4
color = (0, 255, 0)  # Green (BGR)

for image_path in ROOT.glob("*.png"):

    print(f"Processing {image_path.name}")

    mask_path = mask_dir / f"{image_path.stem}.png"
    pred_path = pred_dir / f"{image_path.stem}.png"
    pred_bm_path = pred_bm_dir / f"{image_path.stem}.png"

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print(f"Skipping {image_path.name}")
        continue

    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
    if pred is None:
        print(f"Skipping {image_path.name} due to missing prediction")
        continue

    pred_bm = cv2.imread(str(pred_bm_path), cv2.IMREAD_GRAYSCALE)
    if pred_bm is None:
        print(f"Skipping {image_path.name} due to missing pred_bm")
        continue

    # Binarize mask (works for both 0/1 and 0/255 masks)
    mask = mask > 0
    pred = pred > 0
    pred_bm = pred_bm > 0

    # Create transparent overlay
    overlay = image.copy()
    overlay[mask] = color
    overlay2 = image.copy()
    overlay2[pred] = (0, 0, 255)  # Red (BGR)

    result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    result2 = cv2.addWeighted(image, 1 - alpha, overlay2, alpha, 0)
    overlay3 = image.copy()
    overlay3[pred_bm] = (255, 0, 0)  # Blue (BGR)
    result3 = cv2.addWeighted(image, 1 - alpha, overlay3, alpha, 0)

    # Combined prediction overlay
    overlay4 = image.copy()

    overlay4[pred & ~pred_bm] = (0, 0, 255)    # Red: pred only
    overlay4[pred_bm & ~pred] = (255, 0, 0)    # Blue: pred_bm only
    overlay4[pred & pred_bm] = (255, 0, 255)   # Magenta: overlap

    result4 = cv2.addWeighted(image, 1 - alpha, overlay4, alpha, 0)

    # Save
    cv2.imwrite(str(output_dir / f"{image_path.stem}.jpg"), result)
    cv2.imwrite(str(output_dir / f"{image_path.stem}_pred.jpg"), result2)
    cv2.imwrite(str(output_dir / f"{image_path.stem}_pred_bm.jpg"), result3)
    cv2.imwrite(str(output_dir / f"{image_path.stem}_combined.jpg"), result4)