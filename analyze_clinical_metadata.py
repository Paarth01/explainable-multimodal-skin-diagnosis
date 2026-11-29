
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

DATA_DIR = (
    ROOT / "data" / "processed" / "HAM10000"
)

OUTPUT_DIR = ROOT / "reports" / "clinical_metadata"

# Guard (added 2026-11-29): the outputs below are committed and authoritative; refuse to overwrite them.
import sys
if (OUTPUT_DIR / "age_distribution.csv").exists() and "--force" not in sys.argv:
    sys.exit("reports/clinical_metadata exists and is committed; refusing to overwrite (pass --force only to rebuild deliberately).")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

splits = {
    "train": pd.read_csv(DATA_DIR / "train.csv"),
    "validation": pd.read_csv(DATA_DIR / "validation.csv"),
    "test": pd.read_csv(DATA_DIR / "test.csv"),
}

# -----------------------------------------
# 1. MISSING VALUE ANALYSIS
# -----------------------------------------

missing_records = []

for split_name, df in splits.items():

    for column in ["age", "sex", "localization"]:

        missing_count = df[column].isna().sum()

        missing_records.append({
            "split": split_name,
            "feature": column,
            "missing_count": int(missing_count),
            "missing_percentage": round(
                missing_count / len(df) * 100, 3
            )
        })

missing_df = pd.DataFrame(missing_records)

print("\n========== MISSING VALUES ==========\n")
print(missing_df.to_string(index=False))

missing_df.to_csv(
    OUTPUT_DIR / "missing_values_by_split.csv",
    index=False
)

# -----------------------------------------
# 2. AGE DISTRIBUTION
# -----------------------------------------

age_records = []

for split_name, df in splits.items():

    age = pd.to_numeric(df["age"], errors="coerce")

    age_records.append({
        "split": split_name,
        "count": int(age.notna().sum()),
        "missing": int(age.isna().sum()),
        "mean": age.mean(),
        "median": age.median(),
        "std": age.std(),
        "min": age.min(),
        "max": age.max()
    })

age_df = pd.DataFrame(age_records)

print("\n========== AGE DISTRIBUTION ==========\n")
print(age_df.to_string(index=False))

age_df.to_csv(
    OUTPUT_DIR / "age_distribution.csv",
    index=False
)

# -----------------------------------------
# 3. AGE MISSINGNESS BY DIAGNOSIS
# -----------------------------------------

age_class_records = []

for split_name, df in splits.items():

    for diagnosis, group in df.groupby("dx"):

        age_class_records.append({
            "split": split_name,
            "class": diagnosis,
            "total_images": len(group),
            "missing_age": int(group["age"].isna().sum()),
            "observed_age": int(group["age"].notna().sum())
        })

age_class_df = pd.DataFrame(age_class_records)

print("\n========== AGE MISSINGNESS BY CLASS ==========\n")
print(age_class_df.to_string(index=False))

age_class_df.to_csv(
    OUTPUT_DIR / "age_missingness_by_class.csv",
    index=False
)

# -----------------------------------------
# 4. SEX DISTRIBUTION
# -----------------------------------------

sex_records = []

for split_name, df in splits.items():

    counts = df["sex"].fillna("MISSING").value_counts()

    for category, count in counts.items():

        sex_records.append({
            "split": split_name,
            "category": category,
            "count": int(count)
        })

sex_df = pd.DataFrame(sex_records)

print("\n========== SEX DISTRIBUTION ==========\n")
print(sex_df.to_string(index=False))

sex_df.to_csv(
    OUTPUT_DIR / "sex_distribution.csv",
    index=False
)

# -----------------------------------------
# 5. LOCALIZATION DISTRIBUTION
# -----------------------------------------

location_records = []

for split_name, df in splits.items():

    counts = (
        df["localization"]
        .fillna("MISSING")
        .value_counts()
    )

    for category, count in counts.items():

        location_records.append({
            "split": split_name,
            "localization": category,
            "count": int(count)
        })

location_df = pd.DataFrame(location_records)

print("\n========== LOCALIZATION DISTRIBUTION ==========\n")
print(location_df.to_string(index=False))

location_df.to_csv(
    OUTPUT_DIR / "localization_distribution.csv",
    index=False
)

# -----------------------------------------
# 6. AGE MISSINGNESS BY CLASS AND SPLIT
# -----------------------------------------

print("\n========== ANALYSIS COMPLETED ==========")
print("Reports saved to:", OUTPUT_DIR)
