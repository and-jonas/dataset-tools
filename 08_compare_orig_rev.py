from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SRC = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS")
# =============================================================================
# load and harmonize statistics
# =============================================================================

revised = pd.read_csv(SRC / "all_latest/singleclass/dataset_statistics.csv")
original = pd.read_csv(SRC / "iter1/v1/dataset_src/dataset_statistics.csv")

class_mapping = {
    "Leaf_Damage": "Necrosis",
    "Powdery_Mildew": "PowderyMildew",
    "insect_damage": "PhysicalDamage",
    "Rust": "RustPustule"
}

original["class_name"] = original["class_name"].replace(class_mapping)

# =============================================================================
# identify common samples
# =============================================================================

old_samples = set(original["sample_UID"])
new_samples = set(revised["sample_UID"])

common_samples = old_samples & new_samples

print(f"Old samples: {len(old_samples)}")
print(f"Revised samples: {len(new_samples)}")
print(f"Common samples: {len(common_samples)}")
print(f"Removed samples: {len(old_samples - new_samples)}")
print(f"Added samples: {len(new_samples - old_samples)}")

original = original[original["sample_UID"].isin(common_samples)].copy()
revised = revised[revised["sample_UID"].isin(common_samples)].copy()

# =============================================================================
# Merge tables
# =============================================================================

comparison = original.merge(
    revised,
    on=["sample_UID", "class_name"],
    suffixes=("_old", "_new"),
    how="outer",
    validate="one_to_one",
    indicator=True,
)

# Verify that all sample-class combinations match
unmatched = comparison[comparison["_merge"] != "both"]

if not unmatched.empty:
    raise ValueError(
        f"{len(unmatched)} unmatched sample-class combinations"
    )

comparison = comparison.drop(columns="_merge")

# =============================================================================
# Calculate differences
# =============================================================================

metrics = [
    "n_polygons",
    "n_keypoints",
    "n_pixels",
    "pixel_fraction",
    "n_components",
    "median_component_area",
]

for metric in metrics:
    comparison[f"{metric}_diff"] = (
        comparison[f"{metric}_new"]
        - comparison[f"{metric}_old"]
    )

# =============================================================================
# Identify changes in class presence
# =============================================================================

comparison["presence_change"] = np.select(
    [
        ~comparison["present_old"] & comparison["present_new"],
        comparison["present_old"] & ~comparison["present_new"],
        comparison["present_old"] & comparison["present_new"],
    ],
    [
        "added",
        "removed",
        "present_both",
    ],
    default="absent_both",
)

# =============================================================================
# Summarize
# =============================================================================

# Class presence at image level

presence_summary = comparison.groupby("class_name").agg(
    n_samples=("sample_UID", "size"),
    present_old=("present_old", "sum"),
    present_new=("present_new", "sum"),
    added=("presence_change", lambda x: (x == "added").sum()),
    removed=("presence_change", lambda x: (x == "removed").sum()),
)

presence_summary["net_change"] = (
    presence_summary["present_new"]
    - presence_summary["present_old"]
)

print(presence_summary)

# Annotation counts and pixel coverage

summary = comparison.groupby("class_name")[
    [
        "n_polygons_old",
        "n_polygons_new",
        "n_keypoints_old",
        "n_keypoints_new",
        "n_pixels_old",
        "n_pixels_new",
        "n_components_old",
        "n_components_new",
    ]
].sum(min_count=1)

for metric in [
    "n_polygons",
    "n_keypoints",
    "n_pixels",
    "n_components",
]:
    summary[f"{metric}_diff"] = (
        summary[f"{metric}_new"]
        - summary[f"{metric}_old"]
    )

    summary[f"{metric}_change_pct"] = (
        100 * summary[f"{metric}_diff"]
        / summary[f"{metric}_old"].replace(0, np.nan)
    )

print(summary)