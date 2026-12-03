from pathlib import Path

import fiftyone as fo
from fiftyone import ViewField as F

from utils.cvat_common import load_cvat_dataset

from utils.dataset_statistics import get_segmentation_stats


def cvat2masks(
    data_src: str,
    export_dst: str,
    id_mapping: dict = {
        1: "Leaf",
        2: "Leaf_Damage",
        3: "insect_damage",
        4: "Powdery_Mildew",
    },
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

    label_order = [label_cls for label_cls in id_mapping.values()]
    purged_view = ds.filter_labels(
        "polylines",
        F("label").is_in(label_order),
        only_matches=False,
    )
    filtered_dataset = fo.Dataset()
    filtered_dataset.add_samples(purged_view)

    for sample in filtered_dataset:
        polylines = sample.polylines.polylines
        sorted_polylines = sorted(polylines, key=lambda pln: label_order.index(pln.label))
        sample.polylines.polylines = sorted_polylines
        sample.save()

    filtered_dataset.export(
        export_dir=export_dst,
        dataset_type=fo.types.ImageSegmentationDirectory,
        label_field="polylines",
        mask_targets=id_mapping,
    )

    return get_segmentation_stats(
        dataset=filtered_dataset,
        mask_dir=Path(export_dst) / "labels",
        id_mapping=id_mapping,
    )


def cvat2multimasks(
    data_src: str,
    export_dst: str,
    id_mapping: dict = None,
    cause_mapping: dict = None,
):
    if id_mapping is None:
        id_mapping = {
            1: "Leaf",
            2: "Necrosis_Unknown",
            3: "Necrosis_STB",
            4: "Necrosis_YR",
            5: "Necrosis_TNS",
            6: "Necrosis_SEN",
            7: "PhysicalDamage",
            8: "PowderyMildew",
        }

    if cause_mapping is None:
        cause_mapping = {
            "Unknown": "Necrosis_Unknown",
            "STBConfident": "Necrosis_STB",
            "YRConfident": "Necrosis_YR",
            "TNSConfident": "Necrosis_TNS",
            "SENConfident": "Necrosis_SEN",
        }

    export_path = Path(export_dst)
    export_path.mkdir(parents=True, exist_ok=True)

    ds = load_cvat_dataset(data_src=data_src)

    for sample in ds:
        if sample.polylines is None:
            continue

        for polyline in sample.polylines.polylines:
            if polyline.label == "Physical damage":
                polyline.label = "PhysicalDamage"
            elif polyline.label == "PowderyMildew":
                polyline.label = "PowderyMildew"
            elif polyline.label == "Necrosis":
                cause = polyline.get_attribute_value("cause", default="Unknown")
                if cause not in cause_mapping:
                    raise ValueError(f"Unexpected necrosis cause '{cause}' in {sample.filepath}")
                polyline.label = cause_mapping[cause]

        sample.save()

    label_order = list(id_mapping.values())
    purged_view = ds.filter_labels(
        "polylines",
        F("label").is_in(label_order),
        only_matches=False,
    )

    filtered_dataset = fo.Dataset()
    filtered_dataset.add_samples(purged_view)

    for sample in filtered_dataset:
        if sample.polylines is None:
            continue

        polylines = sample.polylines.polylines
        sorted_polylines = sorted(polylines, key=lambda pln: label_order.index(pln.label))
        sample.polylines.polylines = sorted_polylines
        sample.save()

    filtered_dataset.export(
        export_dir=export_dst,
        dataset_type=fo.types.ImageSegmentationDirectory,
        label_field="polylines",
        mask_targets=id_mapping,
    )

    return get_segmentation_stats(
        dataset=filtered_dataset,
        mask_dir=Path(export_dst) / "labels",
        id_mapping=id_mapping,
    )
