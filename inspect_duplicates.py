
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent

METADATA_DIR = PROJECT_ROOT / "data" / "raw" / "HAM10000"
candidates = [
    METADATA_DIR / "HAM10000_metadata.csv",
    METADATA_DIR / "HAM10000_metadata",
    METADATA_DIR / "HAM10000_metadata.tab",
]
METADATA_FILE = next((f for f in candidates if f.exists()), candidates[0])

sep = "\t" if METADATA_FILE.suffix == ".tab" else ","
df = pd.read_csv(METADATA_FILE, sep=sep)

duplicate_pairs = [
    ("ISIC_0024366", "ISIC_0029861"),
    ("ISIC_0024777", "ISIC_0029938"),
]

for index, pair in enumerate(duplicate_pairs, start=1):

    print(f"\n========== DUPLICATE PAIR {index} ==========")

    result = df[df["image_id"].isin(pair)][
        [
            "image_id",
            "lesion_id",
            "dx",
            "dx_type",
            "age",
            "sex",
            "localization",
            "dataset",
        ]
    ]

    print(result.to_string(index=False))

    if len(result) != 2:
        print("WARNING: Expected exactly two metadata records.")
        continue

    same_lesion = result["lesion_id"].nunique() == 1
    same_diagnosis = result["dx"].nunique() == 1

    print("\nSame lesion ID:", same_lesion)
    print("Same diagnosis:", same_diagnosis)
