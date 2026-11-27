import pandas as pd
from pathlib import Path
import shutil
import cv2

import utils.annotation_utils as au

# we use batch2 of the focus annotations. This is a random sample of batches 1-16 of the symptoms annotation. 
# see O:\Data-Work\22_Plant_Production-CH\224_Digitalisation\Jonas_Anderegg_Files\H_Python_Projects\camera\scripts\00_sample.py

ROOT_DIR = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates")

# -------------------------------------------------------------------------------------------------------------------------------
# Get meta data for the 100 samples in batch2 of the focus annotations
# -------------------------------------------------------------------------------------------------------------------------------

# get recorded source image paths for the 100 samples in batch2
focus_batch2_sample_meta = pd.read_csv(ROOT_DIR / "focus/batch2/src.txt", header=None)[0].tolist()

# get corresponding metadata for the 100 samples in batch2
# meta data for all annotated patches
all_meta = pd.read_csv(ROOT_DIR / "symptoms/meta/04_sample_metadata_uids_design_alliters.csv")

# subset: only meta data for the patches with focus annotations
sub_meta = all_meta[all_meta['source_image_path'].isin(focus_batch2_sample_meta)]

# save meta data 
sub_meta.to_csv(ROOT_DIR / "organs/meta/metadata_batch2.csv", index=False)

# -------------------------------------------------------------------------------------------------------------------------------
# get image patches for annotation
# -------------------------------------------------------------------------------------------------------------------------------

# get coordinates of the symptom- and focus-annotated patches
base_meta_dir = Path(ROOT_DIR / "symptoms")
img_dir = ROOT_DIR / "organs/batch2/img"
patches_dir = ROOT_DIR / "organs/batch2/patches"
control_dir = ROOT_DIR / "organs/batch2/control"

img_dir.mkdir(parents=True, exist_ok=True)
patches_dir.mkdir(parents=True, exist_ok=True)
control_dir.mkdir(parents=True, exist_ok=True)

image_paths = sub_meta['source_image_path'].tolist()

# exclude images that were taken in portrait orientation
exclude_ids = ["137A7449", "137A8049", "137A8149", "137A8616", "BF0A5546", "BF0A5656", "BF0A5801", "BF0A6593", "BF0A6694"]

for image_path in image_paths:

    src_path = Path(image_path)
    if src_path.stem in exclude_ids:
        continue

    # 1) copy the original image
    dst_path = img_dir / src_path.name
    if not dst_path.exists():
        shutil.copy(src_path, dst_path)

    # 2) extract a 4096 x 4096 patch containing the symptom- and focus-annotated region
    img = cv2.imread(str(src_path))
    if img is None:
        continue
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    batch_id = sub_meta.loc[sub_meta["source_image_path"] == image_path, "batch"].iloc[0]
    patch_coords = pd.read_csv(base_meta_dir / batch_id / "control" / (src_path.stem + "_coords.csv"), index_col=0).loc[str(src_path.stem) + ".png"]

    crop_x1, crop_y1, crop_x2, crop_y2 = au.compute_4096_crop_box(img_rgb.shape, patch_coords)
    out = img_rgb[crop_y1:crop_y2, crop_x1:crop_x2]

    out_to_save = out
    if img.shape[1] > img.shape[0]:
        out_to_save = cv2.rotate(out_to_save, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(str(patches_dir / src_path.name), cv2.cvtColor(out_to_save, cv2.COLOR_RGB2BGR))

    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (crop_x1, crop_y1),
        (crop_x2 - 1, crop_y2 - 1),
        (0, 0, 255),
        12,
    )
    patch_x1 = int(round(float(patch_coords["x1"])))
    patch_y1 = int(round(float(patch_coords["y1"])))
    patch_x2 = int(round(float(patch_coords["x2"])))
    patch_y2 = int(round(float(patch_coords["y2"])))
    cv2.rectangle(
        overlay,
        (patch_x1, patch_y1),
        (patch_x2 - 1, patch_y2 - 1),
        (0, 255, 0),
        8,
    )
    cv2.imwrite(str(control_dir / src_path.name), overlay)

    crop_coords = pd.DataFrame(
        {
            "x1": [crop_x1],
            "y1": [crop_y1],
            "x2": [crop_x2],
            "y2": [crop_y2],
            "cx": [(crop_x1 + crop_x2) // 2],
            "cy": [(crop_y1 + crop_y2) // 2],
        },
        index=[f"{src_path.stem}.png"],
    )
    crop_coords.to_csv(control_dir / f"{src_path.stem}_coords.csv")
