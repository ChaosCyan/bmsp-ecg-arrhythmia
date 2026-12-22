"""Dataset constants, WFDB loading, and AAMI beat-label mapping."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

DATABASE_SLUG = "mitdb"
DATABASE_VERSION = "1.0.0"
DATABASE_URL = "https://physionet.org/content/mitdb/1.0.0/"
SAMPLING_RATE = 360
LEAD_NAME = "MLII"
EXPECTED_RECORDS = 48

# Patient-separated training and test sets adapted from the widely used
# inter-patient protocol of de Chazal et al. (IEEE TBME, 2004). Records
# containing paced beats are excluded. The original DS2 list contains record
# 202 while DS1 contains record 201; PhysioNet documents that these two records
# come from the same subject. We therefore move record 202 into DS1 so that no
# subject contributes to both development and held-out evaluation.
DS1_RECORDS = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230", "202",
)
DS2_RECORDS = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
)
EXCLUDED_RECORDS = ("102", "104", "107", "217")

AAMI_FINE_CLASSES = ("N", "S", "V", "F")
CLASS_DESCRIPTIONS = {
    "N": "Normal or bundle-branch-block beat",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular-origin beat (ventricular ectopic or fusion)",
    "F": "Fusion beat",
}

# Primary analysis task: the three-class AAMI2-style grouping used in several
# heartbeat-classification studies. Fusion beats are merged into the
# ventricular-origin class because they contain a ventricular activation
# component and are too sparse for stable patient-separated learning.
TARGET_CLASSES = ("N", "S", "V")
FINE_TO_TARGET = {"N": "N", "S": "S", "V": "V", "F": "V"}

# AAMI EC57 grouping of the MIT-BIH annotation symbols.
AAMI_SYMBOLS = {
    "N": ("N", "L", "R", "e", "j"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
    "Q": ("/", "f", "Q"),
}
SYMBOL_TO_CLASS = {
    symbol: class_name
    for class_name, symbols in AAMI_SYMBOLS.items()
    for symbol in symbols
}


@dataclass
class BeatRecord:
    """One recording after physical calibration and channel selection."""

    record_id: str
    signal_mv: np.ndarray
    fs: int
    lead_name: str
    annotation_samples: np.ndarray
    annotation_symbols: np.ndarray
    annotation_aux: tuple[str, ...]


def validate_protocol() -> None:
    """Raise AssertionError if the predefined patient-disjoint split is broken."""

    ds1, ds2, excluded = set(DS1_RECORDS), set(DS2_RECORDS), set(EXCLUDED_RECORDS)
    assert len(ds1) == 23 and len(ds2) == 21
    assert len(DS1_RECORDS) == len(ds1) and len(DS2_RECORDS) == len(ds2)
    assert len(ds1 | ds2 | excluded) == len(ds1) + len(ds2) + len(excluded) == 48
    assert ds1.isdisjoint(ds2) and ds1.isdisjoint(excluded) and ds2.isdisjoint(excluded)


def download_dataset(data_dir: str | Path, *, verbose: bool = True) -> list[Path]:
    """Download all MIT-BIH records and annotations from PhysioNet.

    The function is idempotent: existing files passing the upstream checksum
    verification are reused.
    """

    import wfdb

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = wfdb.download_records(
        DATABASE_SLUG,
        data_dir,
        version=DATABASE_VERSION,
        records="all",
        annotators="all",
        keep_subdirs=False,
        overwrite=False,
        verbose=verbose,
    )
    return list(paths)


def dataset_files(data_dir: str | Path) -> list[Path]:
    """Return the expected .dat, .hea and .atr files, verifying completeness."""

    data_dir = Path(data_dir)
    files: list[Path] = []
    missing: list[str] = []
    for record in sorted(DS1_RECORDS + DS2_RECORDS + EXCLUDED_RECORDS):
        for ext in (".dat", ".hea", ".atr"):
            path = data_dir / f"{record}{ext}"
            if not path.is_file():
                missing.append(path.name)
            files.append(path)
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} MIT-BIH files: {', '.join(missing[:10])}. "
            "Run `python -m bmsp_ecg.cli download --data-dir data/mitdb` first."
        )
    return files


def sha256_file(path: str | Path) -> str:
    """Compute a SHA-256 digest without loading the entire file into memory."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mlII_record(data_dir: str | Path, record_id: str) -> BeatRecord:
    """Load the MLII lead in physical mV and all reference annotations."""

    import wfdb

    path = Path(data_dir) / record_id
    # The legacy readers provide stable, compact descriptors and are still
    # supported by wfdb 6.x; suppress their deprecation notice locally.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        header = wfdb.rdheader(str(path))
        record = wfdb.rdrecord(str(path), channels=[header.sig_name.index(LEAD_NAME)])
        annotation = wfdb.rdann(str(path), "atr")
    if header.fs != SAMPLING_RATE:
        raise ValueError(f"Unexpected sampling rate for record {record_id}: {header.fs}")
    signal = np.asarray(record.p_signal[:, 0], dtype=np.float64)
    if not np.isfinite(signal).all():
        raise ValueError(f"Non-finite samples in record {record_id}")
    return BeatRecord(
        record_id=record_id,
        signal_mv=signal,
        fs=int(header.fs),
        lead_name=LEAD_NAME,
        annotation_samples=np.asarray(annotation.sample, dtype=np.int64),
        annotation_symbols=np.asarray(annotation.symbol, dtype="U2"),
        annotation_aux=tuple(annotation.aux_note),
    )


def iter_protocol_records() -> Iterable[tuple[str, str]]:
    """Yield (split, record_id) for the 44 patient-separated protocol records."""

    for record_id in DS1_RECORDS:
        yield "train", record_id
    for record_id in DS2_RECORDS:
        yield "test", record_id
