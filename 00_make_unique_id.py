
# ensure that all annotated image patches have a globally unique identifier
# this is necessary for iteration 2 of the dataset, where source images across different batches can have non-unique names
# iteration 1 images already have unique names

from pathlib import Path
import shutil
import csv
import re
import xml.etree.ElementTree as ET

def get_batch_id(directory_name):
    """
    Extract 'i2_batch1' from a directory name such as:
    dataset_i2_batch1_2026_08_15_09_17_37_cvat for images 1.1
    """
    match = re.search(r"(i\d+_batch\d+)", directory_name)

    if not match:
        raise ValueError(
            f"Cannot extract batch ID from: {directory_name}"
        )

    return match.group(1)


def prepare_unique_cvat_exports(src_dir, dst_dir, mapping_csv, exclude_pattern=r"i1_"):

    # Avoid modifying or mixing with an existing processed dataset
    if dst_dir.exists():
        raise FileExistsError(
            f"Destination already exists: {dst_dir}\n"
            "Remove or rename it before running the script again."
        )

    batch_dirs = sorted(
        d for d in src_dir.iterdir() if d.is_dir()
    )

    # exports matching the pattern are copied unchanged (e.g. i1 names are already unique)
    skipped_dirs = [d for d in batch_dirs if re.search(exclude_pattern, d.name)]
    batch_dirs = [d for d in batch_dirs if not re.search(exclude_pattern, d.name)]

    mapping_rows = []
    used_names = set()

    for d in skipped_dirs:
        print(f"Copying without renaming: {d.name}")
        shutil.copytree(d, dst_dir / d.name)

        try:
            skipped_batch_id = get_batch_id(d.name)
        except ValueError:
            skipped_batch_id = ""

        root = ET.parse(d / "annotations.xml").getroot()
        for image in root.findall("image"):
            name = image.get("name")
            mapping_rows.append({
                "batch_id": skipped_batch_id,
                "cvat_export": d.name,
                "original_image_name": name,
                "sample_id": Path(name).stem,
                "new_image_name": name,
            })
            used_names.add(name)

    # Validate before copying
    batch_ids = [get_batch_id(d.name) for d in batch_dirs]

    if len(batch_ids) != len(set(batch_ids)):
        raise ValueError("Batch identifiers are not unique.")

    for batch_dir in batch_dirs:

        batch_id = get_batch_id(batch_dir.name)

        print(f"Processing {batch_id}: {batch_dir.name}")

        target_dir = dst_dir / batch_dir.name

        # Copy complete CVAT export
        shutil.copytree(batch_dir, target_dir)

        xml_path = target_dir / "annotations.xml"
        image_dir = target_dir / "images"

        if not xml_path.is_file():
            raise FileNotFoundError(xml_path)

        tree = ET.parse(xml_path)
        root = tree.getroot()

        for image in root.findall("image"):

            original_name = image.get("name")

            if not original_name:
                raise ValueError(
                    f"Missing image name in {xml_path}"
                )

            original_path = image_dir / original_name

            if not original_path.is_file():
                raise FileNotFoundError(original_path)

            new_name = f"{batch_id}__{Path(original_name).name}"
            new_path = image_dir / new_name

            if new_name in used_names:
                raise ValueError(
                    f"Duplicate generated filename: {new_name}"
                )

            if new_path.exists():
                raise FileExistsError(new_path)

            original_path.rename(new_path)
            image.set("name", new_name)

            used_names.add(new_name)

            mapping_rows.append({
                "batch_id": batch_id,
                "cvat_export": batch_dir.name,
                "original_image_name": original_name,
                "sample_id": Path(new_name).stem,
                "new_image_name": new_name,
            })

        tree.write(
            xml_path,
            encoding="utf-8",
            xml_declaration=True,
        )

    # Save image name mapping
    with open(mapping_csv, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "batch_id",
                "cvat_export",
                "original_image_name",
                "sample_id",
                "new_image_name",
            ],
        )

        writer.writeheader()
        writer.writerows(mapping_rows)

    print(f"\nProcessed {len(batch_dirs)} CVAT exports")
    print(f"Renamed {len(mapping_rows)} images")
    print(f"Output: {dst_dir}")
    print(f"Mapping: {mapping_csv}")


if __name__ == "__main__":

    # Symptoms
    BASE_DIR = Path(
        r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation"
        r"/Jonas_Anderegg_Files/B_Data/01_DL_Datasets"
        r"/03_CANOPY_PROXIMAL_SYMPTOMS/all_latest/dataset_src"
    )

    SRC_DIR = BASE_DIR / "src"
    DST_DIR = BASE_DIR / "src_unique"
    MAPPING_CSV = BASE_DIR / "image_name_mapping.csv"

    prepare_unique_cvat_exports(
        src_dir=SRC_DIR,
        dst_dir=DST_DIR,
        mapping_csv=MAPPING_CSV,
        exclude_pattern=r"i1_",
    )
