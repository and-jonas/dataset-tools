from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shutil

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

dataset_root = Path(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/"
    "B_Data/01_DL_Datasets/05_CANOPY_PROXIMAL_FOCUS/v2/dataset_src/segmentations_export"
)

out_dir = Path(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/20_Datasets_train/Focus"
)

depth_root = Path(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation"
    "/Jonas_Anderegg_Files/E_Work/91_DL"
    "/focus_segmentation/output/scale100"
)

attribution_path = Path(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation"
    "/Jonas_Anderegg_Files/B_Data"
    "/04_DL_datasets_updates/focus/meta"
    "/batch_attribution_samples.csv"
)

# ---------------------------------------------------------------------
# Load batch attribution
# ---------------------------------------------------------------------

attribution = pd.read_csv(
    attribution_path,
    header=None,
    names=["stem", "batch"],
    dtype=str,
)

attribution["stem"] = attribution["stem"].str.strip()
attribution["batch"] = attribution["batch"].str.strip()

if attribution["stem"].duplicated().any():
    raise ValueError("Duplicate sample IDs in batch attribution CSV")

batch_lookup = dict(
    zip(attribution["stem"], attribution["batch"])
)

print(f"Loaded {len(batch_lookup)} batch attributions")

# ---------------------------------------------------------------------
# Index depth maps across batches
# ---------------------------------------------------------------------

depth_lookup = defaultdict(list)

for path in depth_root.glob("batch*/img/*.npy"):
    depth_lookup[path.stem].append(path)

print(f"Indexed {sum(map(len, depth_lookup.values()))} depth maps")

# ---------------------------------------------------------------------
# Process all samples
# ---------------------------------------------------------------------

shutil.copytree(dataset_root, out_dir, dirs_exist_ok=True)
print(f"Copied dataset contents from {dataset_root} to {out_dir}")

image_dir = out_dir / "data"
export_dir = out_dir / "depth"

image_paths = sorted(
    p for p in image_dir.iterdir()
    if p.is_file()
    and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

matched = 0
resolved = 0
missing = []
unresolved = []

for image_path in image_paths:

    stem = image_path.stem
    candidates = depth_lookup.get(stem, [])

    # No depth map
    if not candidates:
        missing.append(stem)
        continue

    # Unique candidate
    if len(candidates) == 1:
        source = candidates[0]

    # Multiple candidates: use batch attribution
    else:
        batch = batch_lookup.get(stem)

        if batch is None:
            unresolved.append(stem)
            continue

        matches = [
            p for p in candidates
            if p.parent.parent.name == batch
        ]

        if len(matches) != 1:
            unresolved.append(stem)
            continue

        source = matches[0]
        resolved += 1

    # Copy selected depth map
    export_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        source,
        export_dir / f"{stem}.npy",
    )

    matched += 1

# -----------------------------------------------------------------
# Summary
# -----------------------------------------------------------------

print(f"RGB images: {len(image_paths)}")
print(f"Depth maps copied: {matched}")
print(f"Duplicates resolved via CSV: {resolved}")
print(f"Missing depth maps: {len(missing)}")
print(f"Unresolved duplicates: {len(unresolved)}")

if missing:
    print("Missing:", missing[:20])

if unresolved:
    print("Unresolved:", unresolved[:20])

# -----------------------------------------------------------------
# QA export: RGB + false-color depth in one directory
# -----------------------------------------------------------------

qa_dir = out_dir / "qa_rgb_depth"
qa_data_dir = qa_dir / "data"
qa_depth_dir = qa_dir / "depth"

qa_data_dir.mkdir(parents=True, exist_ok=True)
qa_depth_dir.mkdir(parents=True, exist_ok=True)

qa_rgb_copied = 0
qa_depth_rendered = 0

for image_path in image_paths:
    stem = image_path.stem
    shutil.copy2(image_path, qa_data_dir / image_path.name)
    qa_rgb_copied += 1

    depth_path = export_dir / f"{stem}.npy"
    if not depth_path.exists():
        continue

    depth = np.load(depth_path)
    finite = np.isfinite(depth)

    if not finite.any():
        continue

    finite_values = depth[finite]
    vmin, vmax = np.percentile(finite_values, [2, 98])

    if vmax <= vmin:
        vmin = float(np.min(finite_values))
        vmax = float(np.max(finite_values))

    if vmax <= vmin:
        vmax = vmin + 1.0

    output_path = qa_depth_dir / f"{stem}.png"
    plt.imsave(output_path, depth, cmap="Spectral", vmin=vmin, vmax=vmax)
    qa_depth_rendered += 1

print(f"QA RGB copied: {qa_rgb_copied}")
print(f"QA depth rendered (Spectral): {qa_depth_rendered}")
print(f"QA directory: {qa_dir}")