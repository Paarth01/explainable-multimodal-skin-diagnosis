
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "HAM10000"

# Guard (added 2026-11-29): the outputs below are committed and authoritative; refuse to overwrite them.
import sys
if (PROJECT_ROOT / "reports" / "dataset_validation" / "class_distribution.csv").exists() and "--force" not in sys.argv:
    sys.exit("reports/dataset_validation exists and is committed; refusing to overwrite (pass --force only to rebuild deliberately).")
IMAGE_DIR = DATASET_DIR / "images"

METADATA_CANDIDATES = [
    DATASET_DIR / "HAM10000_metadata.csv",
    DATASET_DIR / "HAM10000_metadata",
    DATASET_DIR / "HAM10000_metadata.tab",
]
METADATA_FILE = next((f for f in METADATA_CANDIDATES if f.exists()), METADATA_CANDIDATES[0])

EXPECTED_IMAGES = 10015

# --------------------------------------------------
# 1. CHECK PATHS
# --------------------------------------------------

print("\n========== HAM10000 DATASET VERIFICATION ==========\n")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_DIR}\n"
        "Check IMAGE_DIR in the script."
    )

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_FILE}\n"
        "Check METADATA_FILE in the script."
    )

# --------------------------------------------------
# 2. LOAD METADATA
# --------------------------------------------------

sep = "\t" if METADATA_FILE.suffix == ".tab" else ","
df = pd.read_csv(METADATA_FILE, sep=sep)

print("Metadata loaded successfully.")
print("Metadata rows:", len(df))
print("Metadata columns:", list(df.columns))

required_columns = [
    "image_id", "dx", "age", "sex",
    "localization", "lesion_id"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required metadata columns: {missing_columns}"
    )

# --------------------------------------------------
# 3. COUNT IMAGES
# --------------------------------------------------

image_extensions = {".jpg", ".jpeg", ".png"}

image_files = [
    p for p in IMAGE_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in image_extensions
]

image_map = {
    p.stem: p for p in image_files
}

print("\nImage files found:", len(image_files))
print("Expected image count:", EXPECTED_IMAGES)

# --------------------------------------------------
# 4. CHECK MISSING AND UNMATCHED IMAGES
# --------------------------------------------------

metadata_ids = set(df["image_id"].astype(str))
image_ids = set(image_map.keys())

missing_images = sorted(metadata_ids - image_ids)
unmatched_images = sorted(image_ids - metadata_ids)

print("\nImages missing from disk:", len(missing_images))
print("Images without metadata:", len(unmatched_images))

if missing_images:
    print("First missing image IDs:", missing_images[:10])

if unmatched_images:
    print("First unmatched image IDs:", unmatched_images[:10])

# --------------------------------------------------
# 5. CHECK DUPLICATE IMAGE IDs
# --------------------------------------------------

duplicate_ids = df[
    df["image_id"].duplicated(keep=False)
]

print("\nDuplicate metadata image IDs:", len(duplicate_ids))

# --------------------------------------------------
# 6. CHECK CORRUPTED IMAGES
# --------------------------------------------------

corrupted_images = []

for image_id, image_path in image_map.items():
    try:
        with Image.open(image_path) as img:
            img.verify()

    except (UnidentifiedImageError, OSError, ValueError) as error:
        corrupted_images.append((image_id, str(error)))

print("\nCorrupted images:", len(corrupted_images))

if corrupted_images:
    print("Examples:", corrupted_images[:10])

# --------------------------------------------------
# 7. CHECK EXACT DUPLICATE FILE CONTENTS
# --------------------------------------------------

hash_map = {}

for image_path in image_files:
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    hash_map.setdefault(digest, []).append(image_path.name)

duplicate_groups = [
    names for names in hash_map.values() if len(names) > 1
]

print("\nExact duplicate image groups:", len(duplicate_groups))

for group in duplicate_groups[:10]:
    print("Duplicate group:", group)

# --------------------------------------------------
# 8. CHECK CLASS DISTRIBUTION
# --------------------------------------------------

print("\n========== CLASS DISTRIBUTION ==========\n")

class_distribution = df["dx"].value_counts(dropna=False)

print(class_distribution)

# --------------------------------------------------
# 9. CHECK MISSING METADATA
# --------------------------------------------------

print("\n========== MISSING METADATA ==========\n")

print(df[required_columns].isnull().sum())

# --------------------------------------------------
# 10. CHECK LESION IDS
# --------------------------------------------------

print("\n========== LESION INFORMATION ==========\n")

print("Unique lesion IDs:", df["lesion_id"].nunique())
print("Missing lesion IDs:", df["lesion_id"].isnull().sum())

lesion_counts = df["lesion_id"].value_counts()

print(
    "Lesion IDs associated with multiple images:",
    int((lesion_counts > 1).sum())
)

# --------------------------------------------------
# 11. SAVE REPORTS
# --------------------------------------------------

REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_validation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

class_distribution.rename("image_count").to_csv(
    REPORT_DIR / "class_distribution.csv"
)

df[required_columns].isnull().sum().to_csv(
    REPORT_DIR / "missing_metadata.csv"
)

pd.DataFrame({
    "missing_image_ids": pd.Series(missing_images),
}).to_csv(
    REPORT_DIR / "missing_images.csv",
    index=False
)

pd.DataFrame({
    "unmatched_image_ids": pd.Series(unmatched_images),
}).to_csv(
    REPORT_DIR / "unmatched_images.csv",
    index=False
)

pd.DataFrame(
    corrupted_images,
    columns=["image_id", "error"]
).to_csv(
    REPORT_DIR / "corrupted_images.csv",
    index=False
)

print("\nReports saved to:", REPORT_DIR)

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========\n")

print("Image count:", len(image_files))
print("Metadata count:", len(df))
print("Missing images:", len(missing_images))
print("Unmatched images:", len(unmatched_images))
print("Corrupted images:", len(corrupted_images))
print("Duplicate metadata IDs:", len(duplicate_ids))
print("Exact duplicate groups:", len(duplicate_groups))

print("\nVerification script completed.")
