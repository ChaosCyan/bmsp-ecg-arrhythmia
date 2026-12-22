# Data

This project uses the **MIT-BIH Arrhythmia Database, version 1.0.0**, available
from PhysioNet:

<https://physionet.org/content/mitdb/1.0.0/> (DOI: 10.13026/C2F305).

The raw WFDB files are **not committed** to this repository. They are publicly
downloadable and are placed in `data/mitdb/` by:

```powershell
python -m bmsp_ecg download --data-dir data/mitdb
```

The download contains 48 records, each with `.dat`, `.hea`, and `.atr` files
(~90 MB total). The analysis uses the first-channel-equivalent **MLII** lead
selected by signal name; record 114 stores MLII as its second channel, and the
loader handles this by name.

## License and attribution

The database is released under the **Open Data Commons Attribution License
v1.0**. Users must attribute the source. Please cite:

- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia
  Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45–50.
  <https://doi.org/10.1109/51.932724>
- Moody, G., & Mark, R. (2005). *MIT-BIH Arrhythmia Database* (version 1.0.0)
  [Data set]. PhysioNet. <https://doi.org/10.13026/C2F305>
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet:
  Components of a new research resource for complex physiologic signals.
  *Circulation, 101*(23), e215–e220.

## Important subject-identity detail

PhysioNet's usage notes state that records **201 and 202 originate from the
same subject**. The present project therefore moves record 202 from the
conventional DS2 test list into DS1. The final split is 23 development records
(DS1) and 21 held-out records (DS2); no subject appears in both. Paced records
102, 104, 107, and 217 are excluded before either partition is formed.

## Integrity

`wfdb.download_records` uses the checksums published by PhysioNet. The exact
file sizes and SHA-256 hashes of the local download can be reproduced with
`python scripts/check_assets.py` (see repository code documentation). Raw data
remain covered by their upstream license; the authors of this project claim no
ownership of them.

