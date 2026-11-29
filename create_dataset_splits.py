
from pathlib import Path
import hashlib
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "raw" / "HAM10000"

# Guard (added 2026-11-29): the outputs below are committed and authoritative; refuse to overwrite them.
import sys
if (ROOT / "data" / "processed" / "HAM10000" / "splits.csv").exists() and "--force" not in sys.argv:
    sys.exit("data/processed/HAM10000/splits.csv (the authoritative split) exists and is committed; refusing to overwrite (pass --force only to rebuild deliberately).")
IMAGE_DIR = DATA_DIR / "images"
METADATA_CANDIDATES = [
    DATA_DIR / "HAM10000_metadata.csv",
    DATA_DIR / "HAM10000_metadata",
    DATA_DIR / "HAM10000_metadata.tab",
]
METADATA_FILE = next((f for f in METADATA_CANDIDATES if f.exists()), METADATA_CANDIDATES[0])

OUTPUT_DIR = ROOT / "data" / "processed" / "HAM10000"
SEED = 42

EXPECTED_CLASSES = {
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
}

# ==================================================
# 1. LOAD METADATA
# ==================================================

print("\n========== DATASET SPLITTING ==========\n")

sep = "\t" if METADATA_FILE.suffix == ".tab" else ","
df = pd.read_csv(METADATA_FILE, sep=sep)

required = ["image_id", "lesion_id", "dx"]

if df[required].isnull().any().any():
    raise ValueError("Missing image_id, lesion_id or dx found.")

if df["image_id"].duplicated().any():
    raise ValueError("Duplicate metadata image IDs found.")

df["image_id"] = df["image_id"].astype(str)
df["lesion_id"] = df["lesion_id"].astype(str)
df["dx"] = df["dx"].astype(str)

if set(df["dx"].unique()) != EXPECTED_CLASSES:
    raise ValueError("Unexpected or missing diagnosis classes.")

# Every lesion should have one diagnosis.
lesion_class_counts = df.groupby("lesion_id")["dx"].nunique()

if (lesion_class_counts > 1).any():
    raise ValueError(
        "Some lesion IDs have multiple diagnosis labels. "
        "Investigate before splitting."
    )

# ==================================================
# 2. VERIFY IMAGES AND CALCULATE HASHES
# ==================================================

hashes = []

for image_id in df["image_id"]:
    image_path = IMAGE_DIR / f"{image_id}.jpg"

    if not image_path.exists():
        raise FileNotFoundError(f"Missing image: {image_path}")

    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    hashes.append(digest)

df["sha256"] = hashes

print("Original metadata rows:", len(df))
print("Unique lesions:", df["lesion_id"].nunique())

# ==================================================
# 3. AUDIT EXACT DUPLICATES
# ==================================================

duplicate_groups = []

for digest, group in df.groupby("sha256"):
    if len(group) > 1:

        # Identical images must belong to the same lesion
        # and have the same diagnosis.
        if group["lesion_id"].nunique() != 1:
            raise ValueError(
                "Identical image content belongs to different "
                "lesion IDs. Investigate before proceeding."
            )

        if group["dx"].nunique() != 1:
            raise ValueError(
                "Identical images have different diagnoses."
            )

        duplicate_groups.append({
            "sha256": digest,
            "image_ids": ";".join(sorted(group["image_id"])),
            "lesion_id": group["lesion_id"].iloc[0],
            "dx": group["dx"].iloc[0],
            "copies": len(group)
        })

duplicate_audit = pd.DataFrame(duplicate_groups)

# Keep one canonical image for each identical file hash.
# Raw images and original metadata remain untouched.
df = (
    df.sort_values("image_id")
      .drop_duplicates(subset="sha256", keep="first")
      .reset_index(drop=True)
)

print("Exact duplicate groups:", len(duplicate_groups))
print("Images excluded as redundant copies:",
      len(hashes) - len(df))
print("Unique modelling images:", len(df))

# ==================================================
# 4. CREATE LESION-DISJOINT OUTER SPLIT
# ==================================================

X = df["image_id"]
y = df["dx"]
groups = df["lesion_id"]

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

outer_splits = list(outer_splitter.split(X, y, groups))

# First fold is held out for testing.
remaining_idx, test_idx = outer_splits[0]

remaining = df.iloc[remaining_idx].reset_index(drop=True)
test = df.iloc[test_idx].copy()

# ==================================================
# 5. CREATE LESION-DISJOINT VALIDATION SPLIT
# ==================================================

inner_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

inner_splits = list(
    inner_splitter.split(
        remaining["image_id"],
        remaining["dx"],
        remaining["lesion_id"]
    )
)

# First inner fold is held out for validation.
train_idx, val_idx = inner_splits[0]

train = remaining.iloc[train_idx].copy()
val = remaining.iloc[val_idx].copy()

train["split"] = "train"
val["split"] = "validation"
test["split"] = "test"

# ==================================================
# 6. COMBINE PARTITIONS
# ==================================================

split_df = pd.concat(
    [train, val, test],
    ignore_index=True
)

# ==================================================
# 7. VALIDATE LESION SEPARATION
# ==================================================

train_lesions = set(train["lesion_id"])
val_lesions = set(val["lesion_id"])
test_lesions = set(test["lesion_id"])

assert train_lesions.isdisjoint(val_lesions)
assert train_lesions.isdisjoint(test_lesions)
assert val_lesions.isdisjoint(test_lesions)

# ==================================================
# 8. VALIDATE HASH SEPARATION
# ==================================================

train_hashes = set(train["sha256"])
val_hashes = set(val["sha256"])
test_hashes = set(test["sha256"])

assert train_hashes.isdisjoint(val_hashes)
assert train_hashes.isdisjoint(test_hashes)
assert val_hashes.isdisjoint(test_hashes)

# ==================================================
# 9. VALIDATE CLASS REPRESENTATION
# ==================================================

for name, partition in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    missing_classes = EXPECTED_CLASSES - set(partition["dx"])

    if missing_classes:
        raise ValueError(
            f"{name} is missing classes: {missing_classes}. "
            "Try another random seed and recheck."
        )

# ==================================================
# 10. SAVE OUTPUTS
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

columns = [
    "image_id",
    "lesion_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
    "dataset",
    "sha256",
    "split"
]

split_df[columns].to_csv(
    OUTPUT_DIR / "splits.csv",
    index=False
)

train[columns].to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val[columns].to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test[columns].to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

duplicate_audit.to_csv(
    OUTPUT_DIR / "duplicate_audit.csv",
    index=False
)

summary = []

for name, partition in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    for diagnosis in sorted(EXPECTED_CLASSES):
        subset = partition[partition["dx"] == diagnosis]

        summary.append({
            "split": name,
            "class": diagnosis,
            "images": len(subset),
            "lesions": subset["lesion_id"].nunique()
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "split_class_distribution.csv",
    index=False
)

manifest = {
    "random_seed": SEED,
    "original_image_count": len(hashes),
    "unique_modelling_images": len(df),
    "duplicate_groups": len(duplicate_groups),
    "train_images": len(train),
    "validation_images": len(val),
    "test_images": len(test),
    "train_lesions": len(train_lesions),
    "validation_lesions": len(val_lesions),
    "test_lesions": len(test_lesions),
    "grouping_column": "lesion_id",
    "patient_disjoint": False,
    "leakage_checks_passed": True
}

with open(OUTPUT_DIR / "split_manifest.json", "w") as f:
    json.dump(manifest, f, indent=4)

# ==================================================
# 11. PRINT FINAL REPORT
# ==================================================

print("\n========== SPLIT SUMMARY ==========\n")

print("Training images:", len(train))
print("Validation images:", len(val))
print("Testing images:", len(test))

print("\nTraining lesions:", len(train_lesions))
print("Validation lesions:", len(val_lesions))
print("Testing lesions:", len(test_lesions))

print("\nClass distribution:")
print(
    summary_df.pivot(
        index="class",
        columns="split",
        values="images"
    ).fillna(0).astype(int)
)

print("\nLesion overlap: NONE")
print("Exact hash overlap: NONE")
print("All seven classes represented in every split.")

print("\nOutput directory:", OUTPUT_DIR)
print("\nDATASET SPLITTING COMPLETED SUCCESSFULLY.")
