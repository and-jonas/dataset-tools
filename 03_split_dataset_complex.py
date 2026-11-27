
import pandas as pd
from pathlib import Path
from utils import splitter

src_directory = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates/symptoms")
metadata = pd.read_csv(src_directory / "meta" / "04_sample_metadata_uids_design_alliters.csv", dtype={"plot": "Int64"})

# =======================================================================================================
# 1. Leave-one-location-out
# =======================================================================================================

location_splits = splitter.create_splits(
    metadata,
    experiment="location_logo",
    group_column="location_name",
    strategy="logo",
)
location_splits.to_csv("splits/canopy_latest/location_logo.csv", index=False)

# =======================================================================================================
# 2. leave-one-date-out
# =======================================================================================================

date_splits = splitter.create_splits(
    metadata,
    experiment="date_logo",
    group_column="image_acquisition_date",
    strategy="logo",
    min_val_samples=10,
)

date_splits.to_csv("splits/canopy_latest/date_logo.csv", index=False)

# =======================================================================================================
# 3. Genotype-mixture-aware holdout
# =======================================================================================================

genotype_splits = splitter.create_splits(
    metadata,
    experiment="genotype_5fold",
    group_column="genotype_name",
    strategy="groupkfold",
    n_splits=5,
    seed=42,
    min_val_samples=10
)
genotype_splits.to_csv("splits/canopy_latest/genotype_5fold.csv", index=False)

# =======================================================================================================
# 4. Random split
# =======================================================================================================

genotype_splits = splitter.create_splits(
    metadata,
    experiment="random_5fold",
    strategy="random_kfold",
    n_splits=5,
    seed=42,
)
genotype_splits.to_csv("splits/canopy_latest/random_5fold.csv", index=False)

# # =======================================================================================================
# # 4. Create benchmark split
# # =======================================================================================================

# train_set, validation_set, benchmark_metadata, summary = (
#     splitter.create_benchmark_split(
#         metadata,
#         val_fraction=0.2,
#         seed=42,
#         session_columns=(
#             "location_name",
#             "image_acquisition_date",
#         ),
#     )
# )
# benchmark_metadata.groupby("split").size()
# print(summary.to_string())

# # Create full benchmark split DataFrame
# benchmark_split = benchmark_metadata[["sample_UID", "split"]].copy()
# benchmark_split["experiment"] = "benchmark"
# benchmark_split["fold"] = 0
# benchmark_split.to_csv("benchmark_split.csv", index=False)

# # Combine all experiments
# splits = pd.concat(
#     [location_splits, date_splits, genotype_splits],
#     ignore_index=True,
# )
# splits.to_csv("splits.csv", index=False)

# # Merge split assignments with metadata
# df = splits.merge(
#     metadata[
#         [
#             "sample_UID",
#             "location_name",
#             "image_acquisition_date",
#         ]
#     ],
#     on="sample_UID",
#     how="left",
#     validate="many_to_one",
# )

# # Summarize unique locations and dates per split
# group_summary = (
#     df.groupby(["experiment", "fold", "split"])
#     .agg(
#         n_samples=("sample_UID", "size"),
#         locations=("location_name", lambda x: sorted(x.dropna().unique())),
#         dates=("image_acquisition_date", lambda x: sorted(x.dropna().unique())),
#     )
#     .reset_index()
# )

# for (experiment, fold), group in group_summary.groupby(
#     ["experiment", "fold"]
# ):
#     print(f"\n{experiment} - Fold {fold}")

#     train = group[group["split"] == "train"].iloc[0]
#     test = group[group["split"] == "test"].iloc[0]

#     print(f"Train ({train['n_samples']} images):")
#     print(f"  Locations ({len(train['locations'])}): {train['locations']}")
#     print(f"  Dates ({len(train['dates'])}): {train['dates']}")

#     print(f"Test ({test['n_samples']} images):")
#     print(f"  Locations ({len(test['locations'])}): {test['locations']}")
#     print(f"  Dates ({len(test['dates'])}): {test['dates']}")

#     print(
#         f"Location overlap: "
#         f"{sorted(set(train['locations']) & set(test['locations']))}"
#     )
#     print(
#         f"Date overlap: "
#         f"{sorted(set(train['dates']) & set(test['dates']))}"
#     )


# =======================================================================================================
# 4. Create benchmark split -- PREDIMIX
# =======================================================================================================

splits = splitter.create_stratified_sample_splits(
    metadata=metadata,
    experiment="PreDiMix_stratified",
    filters={
        "experiment_name": "PreDiMix",
        "location_name": "uitikon",
        "month_day": ["04-23", "05-21", "06-22"]
    },
    exclude_filters={
        "experiment_name": ["PreDiMix", "CHWW001", "ESWW006", "ESWW007"],
    },
    category_column="image_acquisition_date",
    n_per_category=20,
    n_splits=3,
    allow_reuse=True,
    seed=42
)

splits.to_csv("splits/canopy_latest/PreDiMix_no_train.csv", index=False)


# # DATASET ITERATION 1

# # =======================================================================================================
# # 5. Create original split
# # =======================================================================================================

# # select only the original images belonging to EG (i.e., those with a nonmissing set_original_split value)
# train_set, validation_set, benchmark_metadata = splitter.recreate_original_split(metadata)

# benchmark_metadata.groupby("split").size()

# # Create full benchmark split DataFrame
# benchmark_split = benchmark_metadata[["sample_UID", "split"]].copy()
# benchmark_split["experiment"] = "benchmark_iter1_v1"
# benchmark_split["fold"] = 0
# benchmark_split.to_csv("original_split_iter1.csv", index=False)

# # =======================================================================================================
# # 6. Image-level split
# # =======================================================================================================

# metadata_v1 = metadata[metadata["set_original_split"].notna()].copy()
# image_splits = splitter.create_splits(
#     metadata_v1,
#     experiment="image_5fold",
#     group_column="source_image_path",
#     strategy="groupkfold",
#     n_splits=5,
#     seed=42
# )
# image_splits.to_csv("image_splits_iter1.csv", index=False)


# # =======================================================================================================
# # 6. Plot-level split
# # =======================================================================================================

# metadata_v1 = metadata[metadata["set_original_split"].notna()].copy()
# plot_splits = splitter.create_splits(
#     metadata_v1,
#     experiment="plot_5fold",
#     group_column="plot_UID",
#     strategy="groupkfold",
#     n_splits=5,
#     seed=42
# )
# plot_splits.to_csv("plot_splits_iter1.csv", index=False)

# # =======================================================================================================
# # 8. LOGO Genotype-level split
# # =======================================================================================================

# genotype_splits = splitter.create_splits(
#     metadata_v1,
#     experiment="genotype_logo",
#     group_column="genotype_name",
#     strategy="logo",
#     seed=42
# )
# genotype_splits.to_csv("genotype_splits_iter1.csv", index=False)

# =======================================================================================================
# 4. FOCUS
# =======================================================================================================

src_directory = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates/focus")
metadata = pd.read_csv(src_directory / "meta" / "04_sample_metadata_uids_design_alliters.csv", dtype={"plot": "Int64"})
export_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/05_CANOPY_PROXIMAL_FOCUS/v2/dataset_src/segmentations_export/data")

# list used annotation patches
samples = [f.name for f in export_dir.glob("*.png")]

# get corresponding metadata entries
metadata = metadata[
    metadata["sample_patch_name"].isin(samples)
].copy()

# Where samples have the same name, identify the correct one using the manually made attribution table
attribution_path = src_directory / "meta" / "batch_attribution_samples.csv"
attribution = pd.read_csv(
    attribution_path,
    header=None,
    names=["stem", "batch"],
    dtype=str,
)
# Identify duplicated sample names
duplicates = metadata["sample_patch_name"].duplicated(keep=False)
# Look up the correct batch for each sample
expected_batch = metadata["sample_patch_name"].map(
    lambda x: attribution.set_index("stem").at[Path(x).stem, "batch"] if Path(x).stem in attribution["stem"].values else None
)

# Keep all unique samples, and only the correctly attributed duplicates
metadata = metadata[
    ~duplicates | (metadata["batch"] == expected_batch)
].copy()

# THEN, split
splits = splitter.create_learning_curve_splits(
    metadata=metadata,
    experiment="focus_learning_curve",
    n_validation=50,
    train_fractions=(0.5, 0.75, 0.9, 1.0),
    seed=42,
    id_column="sample_patch_name",
)

splits["sample_UID"] = splits["sample_patch_name"].apply(
    lambda x: Path(x).stem
)

splits.to_csv("learning_curve.csv", index=False)

