"""Leakage-safe clinical metadata preprocessing for HAM10000.

Fits numeric and categorical preprocessing parameters on the training partition
only. Emits feature-level reliability indicators for age, sex and localization.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class ClinicalPreprocessor:
    """Preprocess age, sex and localization with feature-level reliability.

    Reliability semantics:
      * age_reliable = 1 when age is observed and finite; otherwise 0.
      * sex_reliable = 1 for a recognized training category; otherwise 0.
      * localization_reliable = 1 for a recognized training category;
        otherwise 0.

    Explicit "unknown", missing, and unseen categorical values are represented
    by different one-hot columns. All three receive reliability 0 because they
    do not provide a known, learned clinical value. This preserves the
    distinction between what was recorded and whether it is informative.
    """

    VERSION = 1
    REQUIRED_COLUMNS = ("age", "sex", "localization")
    SPECIAL_MISSING = "__MISSING__"
    SPECIAL_UNKNOWN = "__UNKNOWN__"
    SPECIAL_UNSEEN = "__UNSEEN__"

    def __init__(self) -> None:
        self._fitted = False
        self.age_median_: float | None = None
        self.age_mean_: float | None = None
        self.age_scale_: float | None = None
        self.sex_categories_: list[str] = []
        self.localization_categories_: list[str] = []

    @staticmethod
    def _check_columns(frame: pd.DataFrame) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
        missing = [c for c in ClinicalPreprocessor.REQUIRED_COLUMNS
                   if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    @staticmethod
    def _numeric_age(series: pd.Series) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce").astype("float64")
        return values.replace([np.inf, -np.inf], np.nan)

    @classmethod
    def _normalize_category(cls, value: Any) -> str:
        if pd.isna(value):
            return cls.SPECIAL_MISSING
        normalized = str(value).strip().casefold()
        if not normalized:
            return cls.SPECIAL_MISSING
        if normalized == "unknown":
            return cls.SPECIAL_UNKNOWN
        return normalized

    @classmethod
    def _fit_categories(cls, series: pd.Series) -> list[str]:
        observed = {
            cls._normalize_category(v)
            for v in series.tolist()
        }
        ordinary = sorted(
            value for value in observed
            if value not in {
                cls.SPECIAL_MISSING,
                cls.SPECIAL_UNKNOWN,
                cls.SPECIAL_UNSEEN,
            }
        )
        # Always reserve special states so transform has a stable schema.
        return ordinary + [
            cls.SPECIAL_UNKNOWN,
            cls.SPECIAL_MISSING,
            cls.SPECIAL_UNSEEN,
        ]

    def fit(self, train_frame: pd.DataFrame) -> "ClinicalPreprocessor":
        """Fit ONLY on the training partition."""
        self._check_columns(train_frame)
        if train_frame.empty:
            raise ValueError("Cannot fit on an empty training DataFrame.")

        age = self._numeric_age(train_frame["age"])
        observed_age = age.dropna()
        if observed_age.empty:
            raise ValueError(
                "Training age column contains no observed finite values; "
                "cannot calculate median and scaling parameters."
            )

        self.age_median_ = float(observed_age.median())
        self.age_mean_ = float(observed_age.mean())
        scale = float(observed_age.std(ddof=0))
        self.age_scale_ = scale if math.isfinite(scale) and scale > 0 else 1.0

        self.sex_categories_ = self._fit_categories(train_frame["sex"])
        self.localization_categories_ = self._fit_categories(
            train_frame["localization"]
        )
        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Preprocessor is not fitted. Call fit() first.")

    @staticmethod
    def _safe_column_token(value: str) -> str:
        return (
            value.replace("__", "_")
                 .replace(" ", "_")
                 .replace("/", "_")
                 .replace("-", "_")
        )

    def get_feature_names_out(self) -> list[str]:
        self._require_fitted()
        names = [
            "age_scaled",
            "age_reliable",
            "sex_reliable",
            "localization_reliable",
        ]
        names.extend(
            f"sex__{self._safe_column_token(v)}"
            for v in self.sex_categories_
        )
        names.extend(
            f"localization__{self._safe_column_token(v)}"
            for v in self.localization_categories_
        )
        return names

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transform a partition without fitting or changing learned state."""
        self._require_fitted()
        self._check_columns(frame)

        age = self._numeric_age(frame["age"])
        age_reliable = age.notna().astype("float32")
        age_filled = age.fillna(self.age_median_)
        age_scaled = (
            (age_filled - self.age_mean_) / self.age_scale_
        ).astype("float32")

        result = pd.DataFrame(index=frame.index)
        result["age_scaled"] = age_scaled
        result["age_reliable"] = age_reliable

        for source_col, categories, reliability_col, prefix in [
            ("sex", self.sex_categories_, "sex_reliable", "sex"),
            (
                "localization",
                self.localization_categories_,
                "localization_reliable",
                "localization",
            ),
        ]:
            normalized = frame[source_col].map(self._normalize_category)
            category_set = set(categories)
            mapped = normalized.where(
                normalized.isin(category_set),
                self.SPECIAL_UNSEEN,
            )
            reliable = ~mapped.isin(
                [
                    self.SPECIAL_UNKNOWN,
                    self.SPECIAL_MISSING,
                    self.SPECIAL_UNSEEN,
                ]
            )
            result[reliability_col] = reliable.astype("float32")

            for category in categories:
                col = f"{prefix}__{self._safe_column_token(category)}"
                result[col] = (mapped == category).astype("float32")

        # Fixed output order is part of the saved preprocessing contract.
        return result[self.get_feature_names_out()].astype("float32")

    def fit_transform(self, train_frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_frame).transform(train_frame)

    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "version": self.VERSION,
            "required_columns": list(self.REQUIRED_COLUMNS),
            "age": {
                "median": self.age_median_,
                "mean": self.age_mean_,
                "scale": self.age_scale_,
                "scaling": "population_standard_deviation_ddof_0",
                "imputation": "training_median",
            },
            "categories": {
                "sex": self.sex_categories_,
                "localization": self.localization_categories_,
            },
            "reliability_semantics": {
                "age_reliable": "1 if age is observed and finite; else 0",
                "sex_reliable": (
                    "1 for a recognized training category; 0 for unknown, "
                    "missing or unseen"
                ),
                "localization_reliable": (
                    "1 for a recognized training category; 0 for unknown, "
                    "missing or unseen"
                ),
            },
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "ClinicalPreprocessor":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            state = json.load(f)

        if state.get("version") != cls.VERSION:
            raise ValueError(
                f"Unsupported preprocessor version: {state.get('version')}"
            )

        obj = cls()
        age = state["age"]
        obj.age_median_ = float(age["median"])
        obj.age_mean_ = float(age["mean"])
        obj.age_scale_ = float(age["scale"])
        obj.sex_categories_ = list(state["categories"]["sex"])
        obj.localization_categories_ = list(
            state["categories"]["localization"]
        )
        obj._fitted = True
        return obj
