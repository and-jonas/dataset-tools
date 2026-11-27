
from pathlib import Path
import re
import csv
import exifread
import pandas as pd
from datetime import datetime

import pandas as pd
from pathlib import Path

def parse_image_paths(paths):
    records = []

    for path in paths:
        path = Path(path)
        stem = path.stem

        parts = stem.split("_")

        records.append({
            "path": path,
            "filename": path.name,
            "sample_UID": stem,
            "date": pd.to_datetime(parts[0], format="%Y%m%d"),
            "time": pd.to_datetime(parts[1], format="%H%M%S").time(),
            "plot_UID": parts[2],
            "leaf_id": int(parts[3]) if len(parts) > 3 else None,
        })

    return pd.DataFrame(records)


src_directory = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/01_LEAF_SYMPTOMS/version_sympathique_20261104")

# ------------------------------------------------------------------------------------------
# Get Meta information from files names
# ------------------------------------------------------------------------------------------

img_dir = src_directory / "segmentations_export" / "data"

file_paths = [dir for dir in img_dir.iterdir()]
df_img = parse_image_paths(file_paths)

df_img = df_img.astype({
    "path": "string",
    "filename": "string",
    "plot_UID": "string",
    "leaf_id": "Int64",  # Nullable integer, preserving missing values
})

df_img["date"] = pd.to_datetime(df_img["date"])
df_img["time"] = pd.to_datetime(df_img["time"].astype(str), format="%H:%M:%S").dt.time

# ------------------------------------------------------------------------------------------
# Get additional meta information from experimental designs
# ------------------------------------------------------------------------------------------

d_ESWW006 = pd.read_csv(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/A_Experiments/_old/ESWW006_design.csv"
)
d_ESWW007 = pd.read_csv(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/A_Experiments/_old/ESWW007_design.csv"
)
d_ESWW009 = pd.read_csv(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/A_Experiments/_old/ESWW009_design.csv"
)
d_PrediMix = pd.read_csv(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/A_Experiments/_old/Design_CH1306392026_FIELDBOOK_PREDIMIX_Uitikon.csv"
)

# Standardize experimental designs
# ESWW006
d_ESWW006 = d_ESWW006.rename(columns={
    "exp_UID": "experiment_UID",
    "gen_name": "genotype_name",
    "gen_id": "genotype_UID",
    "dis_treat": "treatment_name",
}).copy()

# ESWW007
d_ESWW007 = d_ESWW007.rename(columns={
    "exp_UID": "experiment_UID",
    "gen_id": "genotype_UID",
    "treatment": "treatment_name",
}).copy()

# ESWW009
d_ESWW009 = d_ESWW009.rename(columns={
    "exp_UID": "experiment_UID",
    "gen_id": "genotype_UID",
    "treatment": "treatment_name",
}).copy()

# PreDiMix
d_PrediMix = d_PrediMix.rename(columns={
    "gen_id": "genotype_UID",
    "gen_id1": "genotype_UID1",
    "gen_id2": "genotype_UID2",
}).copy()

# Add missing metadata
for df, experiment_name in [
    (d_ESWW006, "ESWW006"),
    (d_ESWW007, "ESWW007"),
    (d_ESWW009, "ESWW009"),
]:
    df["experiment_name"] = experiment_name

    df["genotype_name1"] = df["genotype_name"]
    df["genotype_UID1"] = df["genotype_UID"]

    df["genotype_name2"] = pd.NA
    df["genotype_UID2"] = pd.NA

    # Not available in original design files
    df["location_name"] = pd.NA
    df["zip_code"] = pd.NA

d_PrediMix["experiment_name"] = "PreDiMix"
d_PrediMix["treatment_name"] = "0"

# Select and combine columns
columns = [
    "experiment_UID",
    "plot_UID",
    "plot",
    "harvest_year",
    "genotype_name",
    "genotype_UID",
    "treatment_name",
    "experiment_name",
    "genotype_name1",
    "genotype_UID1",
    "zip_code",
    "location_name",
    "genotype_name2",
    "genotype_UID2",
]

all_designs = pd.concat(
    [
        d_ESWW006[columns],
        d_ESWW007[columns],
        d_ESWW009[columns],
        d_PrediMix[columns],
    ],
    ignore_index=True,
)

# location and zip code
mask = all_designs["plot_UID"].str.contains("ESWW", case=False, na=False)

all_designs.loc[mask, "location_name"] = "eschikon"
all_designs.loc[mask, "zip_code"] = 8315

# Adjust data types
dtypes = {
    "experiment_UID": "string",
    "plot_UID": "string",
    "plot": "Int64",
    "harvest_year": "Int64",
    "genotype_name": "string",
    "genotype_UID": "string",
    "treatment_name": "string",
    "experiment_name": "string",
    "genotype_name1": "string",
    "genotype_UID1": "Int64",
    "zip_code": "Int64",
    "location_name": "string",
    "genotype_name2": "string",
    "genotype_UID2": "Int64",
}

all_designs = all_designs.astype(dtypes)
all_designs.to_csv(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/A_Experiments/_old/designs.csv",
    index=False,
)

# ------------------------------------------------------------------------------------------
# Merge source metadata with experimental designs
# ------------------------------------------------------------------------------------------

result = df_img.merge(all_designs, how="left", 
                      on=["plot_UID"])
result.to_csv(src_directory / "meta" / "sample_meta.csv", index=False)
