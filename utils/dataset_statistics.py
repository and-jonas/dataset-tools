from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd


def get_segmentation_stats(dataset, mask_dir, id_mapping):
    """Extract per-sample, per-class segmentation statistics."""

    mask_dir = Path(mask_dir)
    records = []

    for sample in dataset:

        sample_uid = Path(sample.filepath).stem

        # Count polygons per class
        polylines = sample.polylines

        polygon_counts = Counter(
            p.label for p in polylines.polylines
        ) if polylines is not None else Counter()

        # Load final exported mask
        mask_path = mask_dir / f"{sample_uid}.png"

        mask = cv2.imread(
            str(mask_path), cv2.IMREAD_UNCHANGED
        )

        if mask is None:
            raise FileNotFoundError(mask_path)

        if mask.ndim != 2:
            raise ValueError(
                f"Expected single-channel mask: {mask_path}"
            )

        total_pixels = mask.size

        for class_id, class_name in id_mapping.items():

            binary = (mask == class_id).astype(np.uint8)
            n_pixels = int(binary.sum())

            if n_pixels > 0:

                n_labels, _, stats, _ = (
                    cv2.connectedComponentsWithStats(
                        binary, connectivity=8
                    )
                )

                component_areas = stats[
                    1:, cv2.CC_STAT_AREA
                ]

                n_components = n_labels - 1

                median_component_area = float(
                    np.median(component_areas)
                )

            else:
                n_components = 0
                median_component_area = np.nan

            records.append({
                "sample_UID": sample_uid,
                "class_name": class_name,
                "present": n_pixels > 0,
                "n_polygons": polygon_counts[class_name],
                "n_keypoints": 0,
                "n_pixels": n_pixels,
                "pixel_fraction": n_pixels / total_pixels,
                "n_components": n_components,
                "median_component_area": median_component_area,
            })

    return pd.DataFrame(records)


def get_keypoint_stats(dataset, id_mapping):
    """Extract per-sample, per-class keypoint statistics."""

    records = []

    for sample in dataset:

        sample_uid = Path(sample.filepath).stem
        keypoints = sample.keypoints

        keypoint_counts = Counter()

        if keypoints is not None:

            for kp in keypoints.keypoints:

                keypoint_counts[kp.label] += len(kp.points)

        for class_id, class_name in id_mapping.items():

            n_keypoints = keypoint_counts[class_name]

            records.append({
                "sample_UID": sample_uid,
                "class_name": class_name,
                "present": n_keypoints > 0,
                "n_polygons": 0,
                "n_keypoints": n_keypoints,
                "n_pixels": np.nan,
                "pixel_fraction": np.nan,
                "n_components": np.nan,
                "median_component_area": np.nan,
            })

    return pd.DataFrame(records)


def combine_sample_stats(*dataframes):
    """Combine statistics from different tasks and batches."""

    df = pd.concat(dataframes, ignore_index=True)

    if df.duplicated(["sample_UID", "class_name"]).any():
        raise ValueError(
            "Duplicate sample-class combinations found"
        )

    return df.sort_values(
        ["sample_UID", "class_name"]
    ).reset_index(drop=True)