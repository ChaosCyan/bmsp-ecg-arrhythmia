"""Write a SHA-256 manifest of the downloaded MIT-BIH files.

Usage:
    python scripts/check_assets.py --data-dir data/mitdb --out results/tables/data_manifest.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bmsp_ecg.data import dataset_files, sha256_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/mitdb")
    parser.add_argument("--out", default="results/tables/data_manifest.csv")
    args = parser.parse_args()
    files = dataset_files(args.data_dir)
    rows = []
    for path in files:
        rows.append(
            {
                "record_id": path.name.split(".")[0],
                "filename": path.name,
                "extension": path.suffix,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["record_id", "extension"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"Wrote {len(frame)} file hashes ({frame['bytes'].sum() / 1e6:.2f} MB) to {out}")


if __name__ == "__main__":
    main()

