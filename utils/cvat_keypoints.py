from pathlib import Path

import cv2
import fiftyone as fo
import numpy as np
import tqdm

from utils.yolov8_export import YOLOv8KeypointExporter

from utils.dataset_statistics import get_keypoint_stats

def cvat2yolopose(
    data_src: str,
    export_dst: str,
    id_mapping: dict = {1: "Pycnidium", 2: "RustPustule"},
    class_sizes={0: 8, 1: 32},
    image_size=(1024, 1024),
):
    labels_path = str(Path(data_src) / "annotations.xml")
    data_path = str(Path(data_src) / "images")

    export_path = Path(export_dst)
    export_path.mkdir(parents=True, exist_ok=True)

    existing_datasets = fo.list_datasets()
    name = "temp_dataset_export"
    if name in existing_datasets:
        dataset = fo.load_dataset(name)
        dataset.delete()

    ds = fo.Dataset.from_dir(
        labels_path=labels_path,
        data_path=data_path,
        dataset_type=fo.types.CVATImageDataset,
        name=name,
    )
    ds.persistent = False

    classes = list(id_mapping.values())
    exporter = YOLOv8KeypointExporter(
        export_dir=export_path,
        split="train",
        data_path ="images",
        labels_path="labels",
        classes=classes,
        class_sizes=class_sizes,
        image_size=image_size,
    )
    ds.export(dataset_exporter=exporter)

    print("Do the following manually:")
    print("append 'kpt_shape: [1,3]' to dataset.yaml")
    print("append 'val: ./images/val/' to dataset.yaml")

    return get_keypoint_stats(
        dataset=ds,
        id_mapping=id_mapping,
    )


def cvat2multiyolopose(
    data_src: str,
    export_dst: str,
    id_mapping: dict = None,
    cause_mapping: dict = None,
    class_sizes: dict = None,
    image_size=(1024, 1024),
):

    if id_mapping is None:
        id_mapping = {
            0: "Pycnidium",
            1: "Rust_BR",
            2: "Rust_YR",
            3: "Rust_Unknown",
        }

    if cause_mapping is None:
        cause_mapping = {
            "BRConfident": "Rust_BR",
            "YRConfident": "Rust_YR",
            "Unknown": "Rust_Unknown",
        }

    if class_sizes is None:
        class_sizes = {
            0: 8,    # Pycnidium
            1: 32,   # Rust_BR
            2: 32,   # Rust_YR
            3: 32,   # Rust_Unknown
        }

    labels_path = str(Path(data_src) / "annotations.xml")
    data_path = str(Path(data_src) / "images")

    export_path = Path(export_dst)
    export_path.mkdir(parents=True, exist_ok=True)

    existing_datasets = fo.list_datasets()
    name = "temp_dataset_export"

    if name in existing_datasets:
        dataset = fo.load_dataset(name)
        dataset.delete()

    ds = fo.Dataset.from_dir(
        labels_path=labels_path,
        data_path=data_path,
        dataset_type=fo.types.CVATImageDataset,
        name=name,
    )
    ds.persistent = False

    # ---------------------------------------------------------
    # Relabel rust keypoints according to their cause
    # ---------------------------------------------------------

    for sample in ds:

        if sample.keypoints is None:
            continue

        for keypoint in sample.keypoints.keypoints:

            if keypoint.label != "RustPustule":
                continue

            cause = keypoint.get_attribute_value(
                "cause", default="Unknown"
            )

            if cause not in cause_mapping:
                raise ValueError(
                    f"Unexpected rust cause '{cause}' "
                    f"in {sample.filepath}"
                )

            keypoint.label = cause_mapping[cause]

        sample.save()

    # ---------------------------------------------------------
    # Export keypoint annotations
    # ---------------------------------------------------------

    classes = list(id_mapping.values())

    exporter = YOLOv8KeypointExporter(
        export_dir=export_path,
        split="train",
        data_path="images",
        labels_path="labels",
        classes=classes,
        class_sizes=class_sizes,
        image_size=image_size,
    )

    ds.export(dataset_exporter=exporter)

    print("Do the following manually:")
    print("append 'kpt_shape: [1,3]' to dataset.yaml")
    print("append 'val: ./images/val/' to dataset.yaml")
    
    return get_keypoint_stats(
        dataset=ds,
        id_mapping=id_mapping,
    )


def yolopose2mask(data_src: str, export_dst: str):
    labels_path = Path(data_src) / "labels"
    data_path = Path(data_src) / "images"

    export_path = Path(export_dst)
    export_path.mkdir(parents=True, exist_ok=True)

    labels = sorted([lbl for lbl in labels_path.rglob("*") if lbl.is_file()])
    images = sorted([img for img in data_path.rglob("*") if img.is_file()])

    print("converting yolopose .txt labels to masks")

    if len(labels) != len(images):
        print(f"different amount images {len(images)} than labels {len(labels)} present, searching for the extra images")

        image_filenames = {p.stem for p in images}
        label_filenames = {p.stem for p in labels}
        common_filenames = image_filenames & label_filenames

        unmatched_image_filenames = image_filenames - label_filenames
        unmatched_images = [p for p in images if p.stem in unmatched_image_filenames]

        for unmatched_image in unmatched_images:
            mask = np.zeros_like(cv2.imread(str(unmatched_image), cv2.IMREAD_GRAYSCALE))
            export_filepath = export_path / (str(unmatched_image.stem) + ".png")
            cv2.imwrite(str(export_filepath), mask)

        images = [p for p in images if p.stem in common_filenames]
        labels = [p for p in labels if p.stem in common_filenames]

    for (label, img) in tqdm.tqdm(zip(labels, images), total=len(labels)):
        if label.stem != img.stem:
            raise Exception(f"Image: {str(img)} and Label: {str(label)} are not matching")

        mask = np.zeros_like(cv2.imread(str(img), cv2.IMREAD_GRAYSCALE))

        with open(str(label), "r") as f:
            lines = f.readlines()

        for line in lines:
            data = list(map(float, line.strip().split()))
            class_id = int(data[0])
            keypoints = data[5:]

            for i in range(0, len(keypoints), 3):
                x, y = keypoints[i : i + 2]
                px = int(x * mask.shape[1])
                py = int(y * mask.shape[0])

                if 0 <= px < mask.shape[1] and 0 <= py < mask.shape[0]:
                    mask[py, px] = class_id + 1

        export_filepath = export_path / (str(label.stem) + ".png")
        cv2.imwrite(str(export_filepath), mask)
