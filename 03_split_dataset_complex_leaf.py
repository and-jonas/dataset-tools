
import pandas as pd
from pathlib import Path
from utils import splitter

out_directory = Path("splits") / "leaf"
src_directory = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/01_DL_Datasets/01_LEAF_SYMPTOMS/version_sympathique_20261104")
metadata = pd.read_csv(src_directory / "meta" / "sample_meta.csv", dtype={"plot": "Int64"})

# =======================================================================================================
# 1. kfold random split
# =======================================================================================================

splits = splitter.create_splits(
    metadata=metadata,
    experiment="random_kfold",
    strategy="random_kfold",
    n_splits=5,
    seed=42,
)

out_directory.mkdir(parents=True, exist_ok=True)
splits.to_csv(out_directory / "random_5fold.csv", index=False)

# =======================================================================================================
# 1. kfold random split
# =======================================================================================================

splits = splitter.create_splits(
    metadata=metadata,
    experiment="random_kfold",
    strategy="random_kfold",
    n_splits=5,
    seed=42,
)

out_directory.mkdir(parents=True, exist_ok=True)
splits.to_csv(out_directory / "random_5fold.csv", index=False)