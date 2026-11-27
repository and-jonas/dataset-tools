"""Reusable group-aware splitting for image metadata, including genotype mixtures."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold, LeaveOneGroupOut
import warnings


def add_split_groups(metadata, group_column, genotype_columns=("genotype_name1", "genotype_name2")):
    """Return metadata with a leakage-safe group ID per row.

    For genotype_name, groups are connected components of genotypes co-occurring
    in images. Images with no genotype receive unique singleton groups.
    """
    df = metadata.copy()
    if group_column != "genotype_name":
        if group_column not in df.columns:
            raise KeyError(group_column)
        if df[group_column].isna().any():
            raise ValueError(f"Missing values in grouping column {group_column!r}; resolve them first")
        df["split_group"] = df[group_column].astype(str)
        return df

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    samples = []
    for _, row in df.iterrows():
        names = sorted({str(row[col]).strip() for col in genotype_columns
                        if pd.notna(row[col]) and str(row[col]).strip()})
        samples.append(names)
        for name in names:
            find(name)
        for name in names[1:]:
            union(names[0], name)

    # Stable IDs independent of row order and union traversal order.
    components = {}
    for name in parent:
        components.setdefault(find(name), []).append(name)
    labels = {name: "genotypes:" + "|".join(sorted(components[find(name)])) for name in parent}
    df["split_group"] = [labels[names[0]] if names else f"missing_genotype_row:{idx}"
                         for idx, names in enumerate(samples)]
    return df


def _single_holdout(df, val_fraction, seed, trials=2000):
    """Choose whole groups, targeting image fraction; deterministic for a seed."""
    rng = np.random.default_rng(seed)
    counts = df.groupby("split_group", sort=True).size()
    groups = counts.index.to_numpy()
    sizes = counts.to_numpy()
    if len(groups) < 2:
        raise ValueError("At least two independent groups are required")
    target = len(df) * val_fraction
    best = None
    for _ in range(trials):
        order = rng.permutation(len(groups))
        selected = []
        total = 0
        for j in order:
            if len(selected) < len(groups) - 1 and abs(total + sizes[j] - target) < abs(total - target):
                selected.append(j)
                total += sizes[j]
        if not selected:
            selected = [int(np.argmin(sizes))]
            total = sizes[selected[0]]
        if len(selected) == len(groups):
            continue
        score = abs(total - target)
        if best is None or score < best[0]:
            best = (score, set(groups[selected]))
    return df["split_group"].isin(best[1]).to_numpy()


from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    train_test_split,
)

def create_splits(
    metadata,
    experiment,
    group_column=None,
    strategy="groupkfold",
    n_splits=5,
    val_fraction=0.2,
    seed=42,
    id_column="sample_UID",
    min_val_samples=None,
):
    """Return long-format train/validation assignments.

    Strategies:
        random: Random sample-level holdout with given validation fraction.
        random_kfold: Random K-fold cross-validation.
        groupkfold: Group-aware K-fold cross-validation.
        logo: Leave-one-group-out cross-validation.
        holdout: Group-aware holdout targeting validation fraction.

    Parameters:
        min_val_samples: Minimum number of validation samples required
            to retain a fold. None disables filtering.
    """
    if strategy == "random_kfold":
        experiment = f"random_{n_splits}fold"

    if metadata[id_column].isna().any() or metadata[id_column].duplicated().any():
        raise ValueError(f"{id_column} must be unique and nonmissing")

    if min_val_samples is not None and min_val_samples < 1:
        raise ValueError("min_val_samples must be >= 1")

    # Random splitting does not require grouping
    if strategy in ("random", "random_kfold"):
        df = metadata.copy()
        df["split_group"] = df[id_column].astype(str)

        indices = np.arange(len(df))

        if strategy == "random_kfold":
            # Non-overlapping validation sets across folds
            splitter = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=seed,
            )
            pairs = splitter.split(indices)

        else:
            # Independent random holdouts
            pairs = [
                train_test_split(
                    indices,
                    test_size=val_fraction,
                    random_state=seed + fold,
                    shuffle=True,
                )
                for fold in range(n_splits)
            ]

    else:
        if group_column is None:
            raise ValueError("group_column is required for group-aware strategies")

        df = add_split_groups(metadata, group_column)
        groups = df["split_group"].to_numpy()

        if strategy == "groupkfold":
            splitter = GroupKFold(n_splits=n_splits)
            pairs = splitter.split(df, groups=groups)

        elif strategy == "logo":
            splitter = LeaveOneGroupOut()
            pairs = splitter.split(df, groups=groups)

        elif strategy == "holdout":
            val_mask = _single_holdout(df, val_fraction, seed)
            pairs = [
                (np.flatnonzero(~val_mask), np.flatnonzero(val_mask))
            ]

        else:
            raise ValueError(
                "strategy must be random, random_kfold, groupkfold, logo, or holdout"
            )

    frames = []
    skipped_folds = 0

    for fold, (train_idx, val_idx) in enumerate(pairs):

        if not len(train_idx) or not len(val_idx):
            raise ValueError(f"Empty partition in fold {fold}")

        # Skip folds with too few validation samples
        if min_val_samples is not None and len(val_idx) < min_val_samples:
            skipped_folds += 1
            continue

        if strategy not in ("random", "random_kfold"):
            groups = df["split_group"].to_numpy()

            if set(groups[train_idx]) & set(groups[val_idx]):
                raise RuntimeError("Group leakage detected")

        fold_df = df[[id_column, "split_group"]].copy()
        fold_df["experiment"] = experiment
        fold_df["fold"] = len(frames)  # Consecutive fold numbering
        fold_df["split"] = "train"

        fold_df.iloc[
            val_idx,
            fold_df.columns.get_loc("split")
        ] = "validation"

        frames.append(
            fold_df[
                ["experiment", "fold", id_column, "split", "split_group"]
            ]
        )

    if not frames:
        raise ValueError(
            f"No folds retained with min_val_samples={min_val_samples}"
        )

    result = pd.concat(frames, ignore_index=True)

    # Summary
    print(f"\nExperiment: {experiment}")
    print(f"Strategy: {strategy}")
    print(f"Seed: {seed}")

    if min_val_samples is not None:
        print(f"Minimum validation samples: {min_val_samples}")
        print(f"Folds retained: {len(frames)}")
        print(f"Folds skipped: {skipped_folds}")

    print("\nSamples per fold:")
    print(
        result.groupby(["fold", "split"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    return result

def create_benchmark_split(
    metadata,
    val_fraction=0.2,
    seed=42,
    session_columns=("location_name", "image_acquisition_date")
):
    df = metadata.copy()
    rng = np.random.default_rng(seed)

    # Identify original and newly annotated images
    original_train_mask = df["set_original_split"].eq("train")
    original_val_mask = df["set_original_split"].eq("validation")

    new_mask = df["set_original_split"].isna()
    new_df = df.loc[new_mask].copy()

    # Define acquisition sessions
    new_df["session"] = (
        new_df[list(session_columns)]
        .astype(str)
        .agg("_".join, axis=1)
    )

    # Target number of test images
    target = round(len(new_df) * val_fraction)

    # Group image indices by acquisition session
    session_indices = {
        session: rng.permutation(group.index.to_numpy()).tolist()
        for session, group in new_df.groupby("session")
    }

    # Allocate test images as evenly as possible across sessions
    selected = []
    session_names = list(session_indices)
    rng.shuffle(session_names)

    while len(selected) < target:
        added = False

        for session in session_names:
            if len(selected) >= target:
                break

            if session_indices[session]:
                selected.append(session_indices[session].pop())
                added = True

        if not added:
            break

    # Assign splits
    df["split"] = "train"

    # Preserve original validation images
    df.loc[original_val_mask, "split"] = "excluded"

    # Assign benchmark validation images
    df.loc[selected, "split"] = "validation"

    train_set = set(
        df.loc[df["split"] == "train", "source_image_path"]
    )
    validation_set = set(
        df.loc[df["split"] == "validation", "source_image_path"]
    )

    # Summary by acquisition session
    summary = (
        new_df.assign(
            split=df.loc[new_df.index, "split"]
        )
        .groupby(["session", "split"])
        .size()
        .unstack(fill_value=0)
    )

    for col in ["train", "test"]:
        if col not in summary:
            summary[col] = 0

    summary["total"] = summary["train"] + summary["validation"]
    summary["validation_fraction"] = summary["validation"] / summary["total"]

    print(f"Original images: {(~new_mask).sum()}")
    print(f"New images: {len(new_df)}")
    print(f"New training images: {(new_mask & df['split'].eq('train')).sum()}")
    print(f"Validation images: {len(validation_set)}")
    print(f"Target validation fraction: {val_fraction:.1%}")
    print(f"Actual validation fraction (new images): {len(selected) / len(new_df):.1%}")

    return train_set, validation_set, df, summary

def recreate_original_split(metadata):

    # select only samples with an existing subset assignment
    df = metadata[metadata["set_original_split"].notna()].copy()

    # Identify original and newly annotated images
    original_train_mask = df["set_original_split"].eq("train")
    original_val_mask = df["set_original_split"].eq("validation")

    old_mask = df["set_original_split"].notna()
    old_df = df.loc[old_mask].copy()

    # preserve original split assignments
    df.loc[original_train_mask, "split"] = "train"
    df.loc[original_val_mask, "split"] = "validation"

    train_set = set(
        df.loc[df["split"] == "train", "sample_UID"]
    )
    validation_set = set(
        df.loc[df["split"] == "validation", "sample_UID"]
    )

    print(f"Original images: {(old_mask).sum()}")
    print(f"New training images: {(old_mask & df['split'].eq('train')).sum()}")
    print(f"Validation images: {len(validation_set)}")
    print(f"Actual validation fraction (new images): {len(validation_set) / len(old_df):.1%}")

    return train_set, validation_set, df



def create_stratified_sample_splits(
    metadata, experiment, filters, category_column, n_per_category,
    n_splits=1, allow_reuse=False, seed=42, exclude_filters=None,
    id_column="sample_UID", image_column="source_image_path"
):
    """Create stratified validation folds with optional exclusion of other samples.

    filters: criteria for validation eligibility.
    exclude_filters: criteria for excluding non-validation samples.
    All remaining samples are assigned to train.
    """
    import warnings

    if n_per_category < 1 or n_splits < 1:
        raise ValueError("n_per_category and n_splits must be positive")

    df = metadata.copy()

    if df[id_column].isna().any() or df[id_column].duplicated().any():
        raise ValueError(f"{id_column} must be unique and nonmissing")
    if df[image_column].isna().any():
        raise ValueError(f"{image_column} contains missing values")

    def apply_filters(data, criteria):
        mask = pd.Series(True, index=data.index)

        for column, values in criteria.items():
            values = values if isinstance(values, (list, tuple, set)) else [values]

            if column == "month_day":
                dates = pd.to_datetime(data["image_acquisition_date"], errors="coerce")
                condition = dates.dt.strftime("%m-%d").isin(values)
            else:
                if column not in data.columns:
                    raise KeyError(column)
                condition = data[column].isin(values)

            mask &= condition

        return mask

    # Identify images eligible for validation
    eligible_mask = apply_filters(df, filters)
    eligible = df.loc[eligible_mask].copy()

    if eligible.empty:
        raise ValueError("No samples match the validation filters")
    if category_column not in eligible.columns:
        raise KeyError(category_column)

    images = eligible[[image_column, category_column]].drop_duplicates()

    if images[category_column].isna().any():
        raise ValueError(f"{category_column} contains missing categories")
    if images[image_column].duplicated().any():
        raise ValueError("Some source images belong to multiple categories")

    rng = np.random.default_rng(seed)

    pools = {
        category: rng.permutation(group[image_column].to_numpy())
        for category, group in images.groupby(category_column, sort=True)
    }

    # Check availability
    for category, pool in pools.items():
        available = len(pool)
        required = n_per_category * n_splits

        if available < n_per_category:
            raise ValueError(
                f"Category {category!r}: {available} images available, "
                f"but {n_per_category} required per fold"
            )

        if available < required:
            message = (
                f"Category {category!r}: {available} images available, "
                f"but {required} required across {n_splits} folds. "
                f"{required - available} validation selections must reuse images."
            )
            if allow_reuse:
                warnings.warn(message, UserWarning, stacklevel=2)
            else:
                raise ValueError(message)

    # Allocate validation images, minimizing reuse across folds
    selections = {}

    for category, pool in pools.items():
        remaining = list(pool)
        selections[category] = []

        for fold in range(n_splits):
            n_unique = min(n_per_category, len(remaining))
            chosen = remaining[:n_unique]
            remaining = remaining[n_unique:]

            if n_unique < n_per_category:
                already_chosen = set(chosen)
                candidates = [img for img in pool if img not in already_chosen]
                extra = rng.choice(candidates, size=n_per_category - n_unique, replace=False)
                chosen = list(chosen) + list(extra)

            selections[category].append(chosen)

    # Identify images to exclude when not selected for validation
    if exclude_filters:
        excluded_images = set(df.loc[apply_filters(df, exclude_filters), image_column])
    else:
        excluded_images = set()

    # Generate assignments for the entire metadata table
    frames = []

    for fold in range(n_splits):
        validation_images = {
            img
            for category in selections
            for img in selections[category][fold]
        }

        fold_df = df[[id_column, image_column]].copy()
        fold_df["experiment"] = experiment
        fold_df["fold"] = fold
        fold_df["split"] = "train"

        fold_df.loc[fold_df[image_column].isin(excluded_images), "split"] = "excluded"
        fold_df.loc[fold_df[image_column].isin(validation_images), "split"] = "validation"
        fold_df["split_group"] = fold_df[image_column].astype(str)

        frames.append(
            fold_df.loc[fold_df["split"] != "excluded",
                        ["experiment", "fold", id_column, "split", "split_group"]]
        )
        
    # Summarize validation sampling
    print(f"\n{'=' * 65}")
    print(f"Experiment: {experiment}")
    print(f"Total samples: {len(df):,}")
    print(f"Total unique source images: {df[image_column].nunique():,}")
    print(f"Eligible validation images: {len(images):,}")
    print(f"Folds: {n_splits}")
    print(f"Validation images per category per fold: {n_per_category}")
    print(f"Allow validation reuse: {allow_reuse}")

    print("\nValidation image availability by category:")
    for category, pool in pools.items():
        required = n_per_category * n_splits
        reused = max(0, required - len(pool))
        print(f"  {category}: {len(pool)} available, {required} requested, {reused} reused")

    # Combine fold assignments
    result = pd.concat(frames, ignore_index=True)

    # Count unique source images rather than sample patches
    image_assignments = result[["fold", "split", "split_group"]].drop_duplicates()

    sample_summary = (
        result.groupby(["fold", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["train", "validation", "excluded"], fill_value=0)
    )

    image_summary = (
        image_assignments.groupby(["fold", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["train", "validation", "excluded"], fill_value=0)
    )

    print("\nSamples (patches) per fold:")
    print(sample_summary.to_string())

    print("\nUnique source images per fold:")
    print(image_summary.to_string())

    # Validation images per category and fold
    validation_summary = (
        result.loc[result["split"] == "validation", ["fold", id_column, "split_group"]]
        .merge(df[[id_column, category_column]], on=id_column)
        .groupby(["fold", category_column])["split_group"]
        .nunique()
        .unstack(fill_value=0)
    )

    print("\nValidation images per category and fold:")
    print(validation_summary.to_string())

    # Check overlap of validation images across folds
    validation_groups = image_assignments.loc[
        image_assignments["split"] == "validation", ["fold", "split_group"]
    ]

    reuse_counts = validation_groups.groupby("split_group")["fold"].nunique()
    n_reused = (reuse_counts > 1).sum()
    repeated_selections = (reuse_counts - 1).clip(lower=0).sum()

    print(f"\nValidation images appearing in multiple folds: {n_reused}")
    print(f"Repeated validation selections across folds: {repeated_selections}")
    print(f"{'=' * 65}\n")

    return result

def create_learning_curve_splits(
    metadata,
    experiment="learning_curve",
    n_validation=50,
    train_fractions=(0.5, 0.75, 0.9, 1.0),
    seed=42,
    id_column="sample_UID",
):
    """Create nested training subsets with a fixed random validation set."""

    df = metadata.copy()

    if df[id_column].isna().any() or df[id_column].duplicated().any():
        raise ValueError(f"{id_column} must be unique and nonmissing")

    if len(df) <= n_validation:
        raise ValueError("Not enough samples for the requested validation set")

    if not all(0 < fraction <= 1 for fraction in train_fractions):
        raise ValueError("Training fractions must be in (0, 1]")

    rng = np.random.default_rng(seed)

    # Randomly shuffle all sample IDs
    sample_ids = rng.permutation(df[id_column].to_numpy())

    # Fixed validation set
    validation_ids = sample_ids[:n_validation]

    # Remaining images, in a fixed random order
    training_ids = sample_ids[n_validation:]

    frames = []

    for fold, fraction in enumerate(sorted(set(train_fractions))):

        n_train = round(len(training_ids) * fraction)

        # Nested subsets: smaller subsets are contained in larger ones
        selected_train_ids = training_ids[:n_train]

        fold_df = pd.DataFrame({
            id_column: np.concatenate([
                selected_train_ids,
                validation_ids,
            ]),
            "split": (
                ["train"] * len(selected_train_ids)
                + ["validation"] * len(validation_ids)
            ),
        })

        fold_df["experiment"] = experiment
        fold_df["fold"] = fold
        fold_df["split_group"] = fold_df[id_column].astype(str)

        frames.append(
            fold_df[
                ["experiment", "fold", id_column, "split", "split_group"]
            ]
        )

    result = pd.concat(frames, ignore_index=True)

    print(f"\nExperiment: {experiment}")
    print(f"Seed: {seed}")
    print(f"Fixed validation images: {n_validation}")

    print("\nSamples per fold:")
    print(
        result.groupby(["fold", "split"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    return result