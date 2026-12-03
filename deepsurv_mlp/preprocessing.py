"""Patient-level partitioning and shared preprocessing for baseline features."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SPLIT_NAMES = ("train", "validation", "test")


def fixed_patient_split(df, split_csv, patient_col):
    """Apply a saved partition. The manifest can include patients outside this cohort."""
    patients = df[patient_col].astype("string")
    manifest = pd.read_csv(split_csv, dtype="string", usecols=[patient_col, "split"])
    assigned_patients = manifest[patient_col]
    for source, ids in (("Cohort", patients), ("Split manifest", assigned_patients)):
        if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
            raise ValueError(f"{source} must contain nonempty, unique patient IDs.")
    if not manifest["split"].isin(SPLIT_NAMES).all():
        raise ValueError("Split manifest values must be train, validation, or test.")

    assignment = patients.map(manifest.set_index(patient_col)["split"])
    missing = int(assignment.isna().sum())
    if missing:
        raise ValueError(f"{missing} cohort patients are missing from the split manifest.")
    parts = tuple(df.loc[assignment.eq(name)] for name in SPLIT_NAMES)
    if any(part.empty for part in parts):
        raise ValueError("The cohort must have patients in train, validation, and test.")
    return parts


def make_preprocessor(*, scale=True):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler() if scale else "passthrough"),
    ])
