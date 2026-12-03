from pathlib import Path
from collections import Counter
from utils.cvat_keypoints import cvat2yolopose, cvat2multiyolopose
from utils.cvat_segmentation import cvat2masks, cvat2multimasks
from utils.dataset_statistics import combine_sample_stats

# ======================================================================================================
# 1) export SYMPTOMS data set - iter1 v1
# ======================================================================================================

# List all relevant CVAT datasets
# Iterate dataset exports to thematical batches based on a desired train / val strategy
BASE_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/iter1/v1/dataset_src")
src_directory = BASE_DIR / "src"
directories = [d for d in src_directory.iterdir() if d.is_dir()]

# count total number of annotated images
total_annotated_images = sum(len(list((d / "images").glob("*.png"))) for d in directories)

# check if there are any duplicate image names across the diretories
image_names = [img.name for d in directories for img in (d / "images").glob("*.png")]
duplicate_image_names = [item for item, count in Counter(image_names).items() if count > 1]
# OK, no duplicates found, we can proceed with the export

# export normal
OUT_DIR = BASE_DIR
stats = []
for directory in directories:
    seg_stats = cvat2masks(
        data_src=str(directory), 
        export_dst=str(BASE_DIR / "segmentation"),
        id_mapping={2: 'Leaf_Damage', 3: 'insect_damage', 4:'Powdery_Mildew'}
    )
    kpt_stats = cvat2yolopose(
        data_src=str(directory), 
        export_dst=str(BASE_DIR / "keypoints"), 
        image_size=(1024, 1024),
        id_mapping={0: 'Pycnidium', 1: 'Rust'}

    )
    stats.extend([seg_stats, kpt_stats])
dataset_stats = combine_sample_stats(*stats)
dataset_stats.to_csv(
    OUT_DIR / "dataset_statistics.csv",
    index=False,
)
# Do a train / val split

# # ======================================================================================================
# # 1) export SYMPTOMS data set - iter1 v2
# # ======================================================================================================

# # List all relevant CVAT datasets
# # Iterate dataset exports to thematical batches based on a desired train / val strategy
# BASE_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/iter1/v2/dataset_src")
# src_directory = BASE_DIR / "src"
# directories = [d for d in src_directory.iterdir() if d.is_dir()]

# # count total number of annotated images
# total_annotated_images = sum(len(list((d / "images").glob("*.png"))) for d in directories)

# # check if there are any duplicate image names across the diretories
# image_names = [img.name for d in directories for img in (d / "images").glob("*.png")]
# duplicate_image_names = [item for item, count in Counter(image_names).items() if count > 1]
# # OK, no duplicates found, we can proceed with the export

# # export normal
# for directory in directories:
#     cvat2masks(
#         data_src=str(directory), 
#         export_dst=str(BASE_DIR / "segmentations_export"),
#         id_mapping={2: 'Necrosis', 3: 'PhysicalDamage', 4:'PowderyMildew'})
#     cvat2yolopose(str(directory), str(BASE_DIR / "keypoints_export"), image_size=(1024, 1024))

# # Do a train / val split

# # ======================================================================================================
# # 1) export SYMPTOMS data set - iter2 v1
# # ======================================================================================================

# # List all relevant CVAT datasets
# # Iterate dataset exports to thematical batches based on a desired train / val strategy
# BASE_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/iter2/dataset_src")
# src_directory = BASE_DIR / "src_unique"
# directories = [d for d in src_directory.iterdir() if d.is_dir()]

# # count total number of annotated images
# total_annotated_images = sum(len(list((d / "images").glob("*.png"))) for d in directories)

# # check if there are any duplicate image names across the diretories
# image_names = [img.name for d in directories for img in (d / "images").glob("*.png")]
# duplicate_image_names = [item for item, count in Counter(image_names).items() if count > 1]
# # OK, no duplicates found, we can proceed with the export

# # export normal
# for directory in directories:
#     cvat2masks(
#         data_src=str(directory), 
#         export_dst=str(BASE_DIR / "segmentations_export"),
#         id_mapping={2: 'Necrosis', 3: 'PhysicalDamage', 4:'PowderyMildew'})
#     cvat2yolopose(str(directory), str(BASE_DIR / "keypoints_export"), image_size=(1024, 1024))

# # Do a train / val split

# # ======================================================================================================
# # 1) export SYMPTOMS data set - all latest
# # ======================================================================================================

# # List all relevant CVAT datasets in all iterations
# BASE_DIR1 = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/iter1/v2/dataset_src")
# src_directory1 = BASE_DIR1 / "src"
# directories1 = [d for d in src_directory1.iterdir() if d.is_dir()]
# BASE_DIR2 = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/iter2/dataset_src")
# src_directory2 = BASE_DIR2 / "src_unique"
# directories2 = [d for d in src_directory2.iterdir() if d.is_dir()]
# directories = directories1 + directories2

# # check if there are any duplicate image names across the diretories and iterations
# image_names = [img.name for d in directories for img in (d / "images").glob("*.png")]
# duplicate_image_names = [item for item, count in Counter(image_names).items() if count > 1]
# # OK, no duplicates found, we can proceed with the export

# # export normal
# OUT_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/all_latest_confirm")
# for directory in directories:
#     # cvat2masks(
#     #     data_src=str(directory), 
#     #     export_dst=str(OUT_DIR / "segmentations_export"),
#     #     id_mapping={2: 'Necrosis', 3: 'PhysicalDamage', 4:'PowderyMildew'})
#     cvat2yolopose(
#         data_src=str(directory), 
#         export_dst=str(OUT_DIR / "keypoints_export"), 
#         image_size=(1024, 1024)
#     )

# Do a train / val split

# ======================================================================================================
# 1) export SYMPTOMS data set - all latest - from single src unique
# ======================================================================================================

BASE_DIR = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/all_latest")
src_directory = BASE_DIR / "dataset_src" / "src_unique"
directories = [d for d in src_directory.iterdir() if d.is_dir()]

# check if there are any duplicate image names across the diretories and iterations
image_names = [img.name for d in directories for img in (d / "images").glob("*.png")]
duplicate_image_names = [item for item, count in Counter(image_names).items() if count > 1]
# OK, no duplicates found, we can proceed with the export

# export single-class
OUT_DIR = BASE_DIR / "singleclass"
stats = []
for directory in directories:
    seg_stats = cvat2masks(
        data_src=str(directory), 
        export_dst=str(OUT_DIR / "segmentation"),
        id_mapping={2: 'Necrosis', 3: 'PhysicalDamage', 4:'PowderyMildew'})
    kpt_stats = cvat2yolopose(
        data_src=str(directory), 
        export_dst=str(OUT_DIR / "keypoints"), 
        image_size=(1024, 1024),
    )
    stats.extend([seg_stats, kpt_stats])
dataset_stats = combine_sample_stats(*stats)
dataset_stats.to_csv(
    OUT_DIR / "dataset_statistics.csv",
    index=False,
)

# export multi-class
OUT_DIR = BASE_DIR / "multiclass"
stats = []
for directory in directories: 
    seg_stats = cvat2multimasks(
        data_src=str(directory),
        export_dst=str(OUT_DIR / "segmentation")
    )
    kpt_stats = cvat2multiyolopose(
        data_src=str(directory), 
        export_dst=str(OUT_DIR / "keypoints"), 
        image_size=(1024, 1024)
    )
    stats.extend([seg_stats, kpt_stats])
dataset_stats = combine_sample_stats(*stats)
dataset_stats.to_csv(
    OUT_DIR / "dataset_statistics.csv",
    index=False,
)

# Do a train / val split

# # ======================================================================================================
# # 2) export FOCUS data set 
# # ======================================================================================================

# # Overwrite the patches with the annotation guide with the original patches to avoid training on the guidance overlay
# # Annotated patches (currently containing guidance overlay)
# ROOT = Path(
#     "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/"
#     "Jonas_Anderegg_Files/B_Data/01_DL_Datasets/"
#     "05_CANOPY_PROXIMAL_FOCUS/v2/dataset_src/src/"
# )
# directories = sorted([d / "images" for d in ROOT.iterdir() if d.is_dir()])
# annotated_samples = [im for d in directories for im in d.glob("*.png")]

# # Original patches
# ROOT = Path(
#     "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/"
#     "Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates/symptoms"
# )
# directories = sorted([d / "patches" for d in ROOT.iterdir() if d.is_dir()])
# all_samples = [im for d in directories for im in d.glob("*.png")]

# # Create lookup: filename stem -> original image
# all_samples_dict = {p.stem: p for p in all_samples}

# # Replace annotated images with originals
# for dst in annotated_samples:
#     src = all_samples_dict.get(dst.stem)
#     if src is None:
#         print(f"No original found for: {dst.name}")
#         continue
#     shutil.copy2(src, dst)

# # List all relevant CVAT datasets
# # Iterate dataset exports to thematical batches based on a desired train / val strategy
# BASE_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/05_CANOPY_PROXIMAL_FOCUS/v2/dataset_src")
# src_directory = BASE_DIR / "src"
# directories = [d for d in src_directory.iterdir() if d.is_dir()]

# # count total number of annotated images
# total_annotated_images = sum(len(list((d / "images").glob("*.png"))) for d in directories)

# # check if there are any duplicate image names across the diretories
# image_names = [img.name for d in directories for img in (d / "images").glob("*.png")]
# duplicate_image_names = [item for item, count in Counter(image_names).items() if count > 1]
# # OK, no duplicates found, we can proceed with the export

# # export normal
# for directory in directories:
#     cvat2masks(
#         data_src=str(directory), 
#         export_dst=str(BASE_DIR / "segmentations_export"),
#         id_mapping={1: 'in_focus'}
#     )

# # Do a train / val split

# # ======================================================================================================
# # 3) export LEAF SYMPTOMS data set 
# # ======================================================================================================

# # List all relevant CVAT datasets in all iterations
# BASE_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/01_LEAF_SYMPTOMS/version_sympathique_20261104/dataset_src")
# src_directory = BASE_DIR / "src"
# directories = [d for d in src_directory.iterdir() if d.is_dir()]

# # check if there are any duplicate image names across the diretories and iterations
# image_names = [img.name for d in directories for img in (d / "images").iterdir() if img.suffix.lower() in ['.png', '.jpg', '.jpeg']]
# duplicate_image_names = [name for name, count in Counter(Path(img).stem for img in image_names).items() if count > 1]
# # OK, no duplicates found, we can proceed with the export

# # export normal
# OUT_DIR = Path(r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/01_LEAF_SYMPTOMS/version_sympathique_20261104")
# for directory in directories:
#     cvat2masks(
#         data_src=str(directory), 
#         export_dst=str(OUT_DIR / "segmentations_export"),
#         id_mapping={1: 'Leaf', 2: 'Leaf_Damage', 3: 'insect_damage', 4:'Powdery_Mildew'})
#     cvat2yolopose(str(directory), str(OUT_DIR / "keypoints_export"), image_size=(1024, 1024))
