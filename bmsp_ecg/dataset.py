"""End-to-end construction of the beat-level analysis tables."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import (
    AAMI_FINE_CLASSES,
    DS1_RECORDS,
    SYMBOL_TO_CLASS,
    TARGET_CLASSES,
    dataset_files,
    iter_protocol_records,
    load_mlII_record,
    validate_protocol,
)
from .detection import detection_metrics, pan_tompkins
from .features import extract_beat_features
from .preprocessing import bandpass_filter


@dataclass
class FeatureDataset:
    """Feature tables, raw normalized shapes, labels, and detection benchmark."""

    features: pd.DataFrame
    shape: np.ndarray
    metadata: pd.DataFrame
    detection: pd.DataFrame
    elapsed_s: float

    @property
    def labels(self) -> np.ndarray:
        return self.metadata["target_class"].to_numpy()

    @property
    def records(self) -> np.ndarray:
        return self.metadata["record_id"].to_numpy()

    @property
    def split(self) -> np.ndarray:
        return np.where(np.isin(self.records, list(DS1_RECORDS)), "train", "test")

    def design_matrix(self) -> pd.DataFrame:
        """Bind handcrafted columns and named normalized-shape columns."""

        shape_frame = pd.DataFrame(
            self.shape,
            columns=[f"shape_{i:03d}" for i in range(self.shape.shape[1])],
            index=self.features.index,
        )
        return pd.concat([self.features, shape_frame], axis=1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "features": self.features,
                "shape": self.shape,
                "metadata": self.metadata,
                "detection": self.detection,
                "elapsed_s": self.elapsed_s,
            },
            path,
            compress=0,
        )

    @classmethod
    def load(cls, path: str | Path) -> "FeatureDataset":
        payload = joblib.load(path)
        return cls(**payload)


def build_feature_dataset(
    data_dir: str | Path,
    *,
    pre_ms: int = 250,
    post_ms: int = 400,
    verbose: bool = True,
) -> FeatureDataset:
    """Filter signals, benchmark QRS detection, and extract features for all beats."""

    start = time.perf_counter()
    validate_protocol()
    dataset_files(data_dir)
    feature_parts: list[pd.DataFrame] = []
    shape_parts: list[np.ndarray] = []
    meta_parts: list[pd.DataFrame] = []
    detection_rows: list[dict[str, float | int | str]] = []

    for split, record_id in iter_protocol_records():
        record = load_mlII_record(data_dir, record_id)
        filtered = bandpass_filter(
            record.signal_mv,
            record.fs,
            low_hz=0.5,
            high_hz=40.0,
            order=4,
        )
        detected = pan_tompkins(filtered, record.fs)
        all_beat_symbols = np.isin(record.annotation_symbols, list(SYMBOL_TO_CLASS))
        reference_beats = record.annotation_samples[all_beat_symbols]
        det = detection_metrics(reference_beats, detected.peak_indices, record.fs, tolerance_ms=150.0)
        detection_rows.append({"split": split, "record_id": record_id, **det})

        beats = extract_beat_features(record, filtered, pre_ms=pre_ms, post_ms=post_ms)
        feature_parts.append(beats.features)
        shape_parts.append(beats.shape.astype(np.float32))
        meta_parts.append(beats.metadata)
        if verbose:
            print(
                f"[{split} {record_id}] usable beats={len(beats.metadata):5d} "
                f"| QRS Se={det['sensitivity']:.4f} PPV={det['ppv']:.4f}",
                flush=True,
            )

    features = pd.concat(feature_parts, ignore_index=True)
    shape = np.vstack(shape_parts)
    metadata = pd.concat(meta_parts, ignore_index=True)
    detection = pd.DataFrame(detection_rows)
    elapsed = float(time.perf_counter() - start)
    if verbose:
        print(
            f"Feature dataset: {len(metadata):,} beats x {features.shape[1]} handcrafted "
            f"+ {shape.shape[1]} shape samples; elapsed {elapsed:.1f} s",
            flush=True,
        )
    return FeatureDataset(
        features=features,
        shape=shape,
        metadata=metadata,
        detection=detection,
        elapsed_s=elapsed,
    )


def dataset_summary(dataset: FeatureDataset) -> pd.DataFrame:
    """Count usable beats by split and AAMI class with column percentages."""

    table = pd.crosstab(dataset.records, dataset.labels).reindex(
        columns=list(TARGET_CLASSES), fill_value=0
    )
    split_by_record = dataset.metadata.groupby("record_id", sort=True)["target_class"].size()
    table = table.loc[split_by_record.index]
    records = list(table.index)
    table.insert(0, "split", ["train" if r in DS1_RECORDS else "test" for r in records])
    counts = table.groupby("split", sort=False)[list(TARGET_CLASSES)].sum()
    counts["total"] = counts.sum(axis=1)
    for cls in TARGET_CLASSES:
        counts[f"{cls}_percent"] = counts[cls] / counts["total"] * 100.0
    counts["records"] = table.groupby("split", sort=False).size()
    return counts.reset_index()


def fine_label_summary(dataset: FeatureDataset) -> pd.DataFrame:
    """Report usable beats before and after merging fusion into ventricular."""

    rows = []
    split = dataset.split
    for cls in AAMI_FINE_CLASSES:
        mask = dataset.metadata["aami_class"].to_numpy() == cls
        rows.append(
            {
                "fine_aami_class": cls,
                "primary_target_class": {"N": "N", "S": "S", "V": "V", "F": "V"}[cls],
                "train": int(np.sum(mask & (split == "train"))),
                "test": int(np.sum(mask & (split == "test"))),
                "total": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)
