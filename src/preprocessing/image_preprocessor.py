from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image, UnidentifiedImageError


REQUIRED_COLUMNS = {"image_id", "dx", "split"}


def resolve_image_path(images_dir: str | Path, image_id: str) -> Path:
    """Resolve a HAM10000 image ID to its image file."""
    root = Path(images_dir)
    value = str(image_id).strip()
    candidate = Path(value)

    if candidate.suffix:
        path = root / candidate.name
        if path.is_file():
            return path
        raise FileNotFoundError(f"Image not found for {image_id!r}: {path}")

    for suffix in (".jpg", ".jpeg", ".png"):
        path = root / f"{value}{suffix}"
        if path.is_file():
            return path

    raise FileNotFoundError(f"No JPG/JPEG/PNG image found for image_id={image_id!r} in {root}")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: str | Path) -> tuple[int, int]:
    """Verify that an image can be decoded and return its original width/height."""
    path = Path(path)
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            return image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unreadable image: {path}: {exc}") from exc


def validate_split_frames(frames: dict[str, pd.DataFrame]) -> None:
    """Check split schemas, IDs, labels, split tags and cross-split ID uniqueness."""
    seen: set[str] = set()

    for partition in ("train", "validation", "test"):
        if partition not in frames:
            raise ValueError(f"Missing partition: {partition}")

        frame = frames[partition]
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{partition}: missing required columns {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{partition}: split CSV is empty")
        if frame["image_id"].isna().any():
            raise ValueError(f"{partition}: image_id contains missing values")
        if frame["dx"].isna().any():
            raise ValueError(f"{partition}: dx contains missing labels")

        ids = frame["image_id"].astype(str).str.strip()
        if ids.eq("").any():
            raise ValueError(f"{partition}: image_id contains blank values")
        if ids.duplicated().any():
            duplicates = ids[ids.duplicated()].tolist()[:10]
            raise ValueError(f"{partition}: duplicate image IDs: {duplicates}")

        overlap = seen.intersection(ids.tolist())
        if overlap:
            raise ValueError(f"Image IDs occur in multiple partitions: {sorted(overlap)[:10]}")
        seen.update(ids.tolist())

        if "split" in frame.columns:
            tags = frame["split"].astype(str).str.strip().str.lower()
            if not tags.eq(partition).all():
                raise ValueError(f"{partition}: split column contains unexpected values")


def prepare_partition(
    frame: pd.DataFrame,
    partition: str,
    images_dir: str | Path,
    output_csv: str | Path,
    verify_sha256: bool = True,
) -> dict:
    """Validate all images in one partition and save a manifest CSV."""
    rows = []
    errors = []

    for row in frame.to_dict(orient="records"):
        image_id = str(row["image_id"]).strip()
        try:
            path = resolve_image_path(images_dir, image_id)
            width, height = inspect_image(path)

            expected_hash = row.get("sha256")
            actual_hash = None
            if verify_sha256 and pd.notna(expected_hash) and str(expected_hash).strip():
                actual_hash = sha256_file(path)
                if actual_hash.lower() != str(expected_hash).strip().lower():
                    raise ValueError(
                        f"SHA-256 mismatch for {image_id}: expected {expected_hash}, got {actual_hash}"
                    )

            rows.append({
                **row,
                "image_file": path.name,
                "image_width": width,
                "image_height": height,
                "verified_sha256": actual_hash or "",
            })
        except Exception as exc:
            errors.append({"image_id": image_id, "error": str(exc)})

    if errors:
        error_path = Path(output_csv).with_name(f"image_validation_errors_{partition}.csv")
        pd.DataFrame(errors).to_csv(error_path, index=False)
        raise RuntimeError(
            f"{partition}: {len(errors)} image validation error(s). "
            f"Details: {error_path}"
        )

    result = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)

    return {
        "partition": partition,
        "rows": len(result),
        "output": str(output_csv),
        "sha256_verified": bool(verify_sha256 and "sha256" in frame.columns),
    }
