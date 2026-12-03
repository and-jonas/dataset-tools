from pathlib import Path
from src.data.loader import load_dl_dataset
import fiftyone as fo
from fiftyone import ViewField as F
from PIL import Image
import numpy as np
from tqdm import tqdm

# ==========================================================================================
# SEGMENTATION - CANOPY - MULTICLASS 
# ==========================================================================================

# path to data set
# dataset_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/20_Datasets_train/ZenklEtAl2026/EFDv2_segmentation")
dataset_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/all_latest/multiclass/segmentation")

# load data set
if "symptoms_dataset" in fo.list_datasets():
    fo.delete_dataset("symptoms_dataset")
dataset = load_dl_dataset(
    root_dir=dataset_dir,
    name="symptoms_dataset",
    type="seg"
    )

# add field indicating which classes are present in each sample
for sample in tqdm(dataset):
    mask = np.array(Image.open(sample.ground_truth.mask_path))
    sample["classes_present"] = np.unique(mask).tolist()
    sample.save()

# # create a dataset view: show only samples matching certain criteria
# dataset.compute_metadata()
# pm = dataset.match(F("classes_present").contains(4))

# make temporary fields to show different classes in different colors for inspection
classes = {
    1: "Leaf",
    2: "Necrosis_Unknown",
    3: "Necrosis_STB",
    4: "Necrosis_YR",
    5: "Necrosis_TNS",
    6: "Necrosis_SEN",
    7: "PhysicalDamage",
    8: "PowderyMildew",
}

for sample in tqdm(dataset):
    mask = np.array(Image.open(sample.ground_truth.mask_path))    
    for class_id, class_name in classes.items():
        class_mask = (mask == class_id).astype(np.uint8)
        if np.any(class_mask):
            sample[class_name] = fo.Segmentation(mask=class_mask)    
    sample.save()

session = fo.launch_app(dataset)

## OPTIONAl (for review): add cvat id for reordering
# SRC = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/iter1/v2/dataset_src/src")

# import xml.etree.ElementTree as ET
# from pathlib import Path

# image_mapping = {}

# for xml_path in sorted(SRC.rglob("annotations.xml")):

#     print(f"Processing XML: {xml_path}")

#     root = ET.parse(xml_path).getroot()

#     task_name = root.findtext("meta/task/name")

#     if task_name is None:
#         task_name = xml_path.parent.name

#     for image in root.findall("image"):

#         uid = Path(image.attrib["name"]).stem
#         cvat_id = int(image.attrib["id"])

#         if uid in image_mapping:
#             raise ValueError(f"Duplicate image UID: {uid}")

#         image_mapping[uid] = {
#             "cvat_task": task_name,
#             "cvat_id": cvat_id,
#         }

# print(f"Found {len(image_mapping)} images")

# for sample in dataset:

#     uid = Path(sample.filepath).stem

#     info = image_mapping.get(uid)

#     sample["cvat_task"] = info["cvat_task"] if info else None
#     sample["cvat_id"] = info["cvat_id"] if info else None

#     sample.save()

# view = dataset.sort_by([
#     ("cvat_task", 1),
#     ("cvat_id", 1),
# ])

# session.view = view

# session.refresh()
## session.view = pm

# ==========================================================================================
# SEGMENTATION - CANOPY - SINGLECLASS 
# ==========================================================================================

# path to data set
# dataset_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/20_Datasets_train/ZenklEtAl2026/EFDv2_segmentation")
dataset_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/all_latest/singleclass/segmentation")

# load data set
if "symptoms_dataset" in fo.list_datasets():
    fo.delete_dataset("symptoms_dataset")
dataset = load_dl_dataset(
    root_dir=dataset_dir,
    name="symptoms_dataset",
    type="seg"
    )

# add field indicating which classes are present in each sample
for sample in tqdm(dataset):
    mask = np.array(Image.open(sample.ground_truth.mask_path))
    sample["classes_present"] = np.unique(mask).tolist()
    sample.save()

# # create a dataset view: show only samples matching certain criteria
# dataset.compute_metadata()
# pm = dataset.match(F("classes_present").contains(4))

for sample in tqdm(dataset):
    mask = np.array(Image.open(sample.ground_truth.mask_path))    
    for class_id, class_name in classes.items():
        class_mask = (mask == class_id).astype(np.uint8)
        if np.any(class_mask):
            sample[class_name] = fo.Segmentation(mask=class_mask)    
    sample.save()

session = fo.launch_app(dataset)

# ==========================================================================================
# KEYPOINTS - CANOPY - MULTICLASS
# ==========================================================================================

dataset_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/03_CANOPY_PROXIMAL_SYMPTOMS/all_latest/singleclass/keypoints")

# load data set
if "symptoms_dataset" in fo.list_datasets():
    fo.delete_dataset("symptoms_dataset")
dataset = load_dl_dataset(
    root_dir=dataset_dir,
    name="symptoms_dataset",
    type="kpt",
    max_samples=10
    )

one_sample = dataset.first()

# small subset for testing
subset = dataset

# draw each keypoint as an open circle (closed, unfilled polyline) so the object stays visible
CIRCLE_RADIUS_PX = {"Pycnidium": 6, "RustPustule": 16}  # label -> radius in pixels
IMAGE_SIZE = 1024
N_VERTICES = 24
angles = np.linspace(0, 2 * np.pi, N_VERTICES, endpoint=False)

for sample in tqdm(subset):
    polylines = []
    if sample.keypoints is not None:
        for kp in sample.keypoints.keypoints:
            r = CIRCLE_RADIUS_PX.get(kp.label, 8) / IMAGE_SIZE
            for x, y in kp.points:
                polylines.append(
                    fo.Polyline(
                        label=kp.label,
                        points=[[(x + r * np.cos(a), y + r * np.sin(a)) for a in angles]],
                        closed=True,
                        filled=False,
                    )
                )
    sample["kp_circles"] = fo.Polylines(polylines=polylines)
    sample.save()

# one color per class; the original filled keypoints are hidden in favor of the circles
color_scheme = fo.ColorScheme(
    color_by="value",
    fields=[
        {
            "path": "kp_circles",
            "colorByAttribute": "label",
            "valueColors": [
                {"value": "Pycnidium", "color": "#ffff00"},
                {"value": "RustPustule", "color": "#ff0000"},
            ],
        }
    ],
    line_width=2,
)

fo.app_config.show_label = False
fo.app_config.show_confidence = False
fo.app_config.show_tooltip = False

view = subset.select_fields("kp_circles")

session = fo.launch_app(
    view,
    color_scheme=color_scheme,
)

# SEGMENTATION - LEAF ==========================================================================================

# path to data set
dataset_dir = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/01_LEAF_SYMPTOMS/version_sympathique_20261104/segmentations_export")

# load data set
if "symptoms_dataset" in fo.list_datasets():
    fo.delete_dataset("symptoms_dataset")
dataset = load_dl_dataset(
    root_dir=dataset_dir,
    name="symptoms_dataset",
    type="seg"
    )

# add field indicating which classes are present in each sample
for sample in tqdm(dataset):
    mask = np.array(Image.open(sample.ground_truth.mask_path))
    sample["classes_present"] = np.unique(mask).tolist()
    sample.save()

# # create a dataset view: show only samples matching certain criteria
# dataset.compute_metadata()
# pm = dataset.match(F("classes_present").contains(4))

# make temporary fields to show different classes in different colors for inspection
classes = {
    1: "Leaf",
    2: "Leaf_Damage",
    3: "insect_damage",
    4: "Powdery_Mildew"
}

for sample in tqdm(dataset):
    mask = np.array(Image.open(sample.ground_truth.mask_path))    
    for class_id, class_name in classes.items():
        class_mask = (mask == class_id).astype(np.uint8)
        if np.any(class_mask):
            sample[class_name] = fo.Segmentation(mask=class_mask)    
    sample.save()

session = fo.launch_app(dataset)