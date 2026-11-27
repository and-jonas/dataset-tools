from pathlib import Path

import fiftyone as fo


def load_cvat_dataset(
    data_src: str,
    temp_dataset_name: str = "temp_dataset_export",
):
    labels_path = str(Path(data_src) / "annotations.xml")
    data_path = str(Path(data_src) / "images")

    if temp_dataset_name in fo.list_datasets():
        fo.delete_dataset(temp_dataset_name)

    dataset = fo.Dataset.from_dir(
        labels_path=labels_path,
        data_path=data_path,
        dataset_type=fo.types.CVATImageDataset,
        name=temp_dataset_name,
    )
    dataset.persistent = False

    return dataset
