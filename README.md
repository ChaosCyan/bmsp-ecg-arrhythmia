<section class="doccover">
  <div class="sidebar"></div>
  <div class="inner">
    <div class="eyebrow">BIOMEDICAL SIGNAL PROCESSING · FALL 2026</div>
    <h1>Code Documentation<br>&amp; README</h1>
    <div class="tag">Interpretable single-lead ECG arrhythmia classification<br>A subject-disjoint, reproducible pipeline on MIT-BIH</div>
    <div class="accent"></div>
    <div class="info">
      <b>Author:</b> Anonymous course project author<br>
      <b>Student ID:</b> withheld in public release<br>
      <b>Course:</b> Biomedical Signal Processing · Fall 2026<br>
      <b>Instructor:</b> Dr. DUAN Fang · Huaqiao University<br>
      <b>Release:</b> v1.0.0 · 22 December 2026
    </div>
  </div>
  <div class="foot">Companion document to the Course Design Report · Code: <b>https://github.com/ChaosCyan/bmsp-ecg-arrhythmia</b></div>
</section>

# Code Documentation and README

## 1. Project at a Glance

This repository is the complete, reproducible implementation of the Fall 2026
Biomedical Signal Processing course project prepared by an **anonymous course project author**.

> **Public-release note.** Personal identifying information (name, student ID, and personal contact details) is intentionally omitted from this public repository and its history. An identified copy was retained separately for private course submission.
It investigates whether an interpretable, classical signal-processing pipeline
can classify single-lead heartbeats **across unseen patients**.

**Research question.** Given only the MLII lead of an ECG and beat-level
reference annotations, how well can a fixed feature-based pipeline distinguish
normal beats (N), supraventricular ectopic beats (S), and ventricular-origin
beats (V, including fusion beats) when every test patient is absent from model
development?

The pipeline follows the full path required by the assignment:
**data acquisition and understanding → preprocessing → QRS detection and beat
segmentation → feature extraction → classification and analysis**. It uses the
MIT-BIH Arrhythmia Database v1.0.0 and a **strictly subject-disjoint** split of
23 development records and 21 held-out test records.

### Headline results (held-out DS2, one evaluation)

| Item | Result |
|---|---:|
| Selected model | **Random forest (unweighted; full features)** |
| Test beats / patients | **47,550 / 21** |
| Accuracy | **92.85%** |
| Macro-F1 (primary selection metric) | **0.629** |
| Balanced accuracy | **62.91%** |
| Macro one-vs-rest AUROC | **0.855** |
| Per-class F1 (N / S / V) | **0.961 / 0.119 / 0.807** |
| Pan–Tompkins-style QRS detector, pooled 44-record sensitivity / PPV | **99.31% / 99.39%** |

Macro-F1 is the unweighted mean of the three class-specific F1 scores; it is the
primary model-selection criterion because accuracy alone would be dominated by
the normal class. The test split was never used for training, feature selection,
hyperparameter tuning, threshold selection, or model selection.

## 2. Repository Structure

```text
bmsp-ecg-arrhythmia/
├── bmsp_ecg/                    # installed-style Python package
│   ├── data.py                  # data constants, labels, WFDB loading/download
│   ├── preprocessing.py         # zero-phase Butterworth band-pass
│   ├── detection.py             # self-contained Pan–Tompkins-style detector
│   ├── features.py              # 45 interpretable + 234 shape features
│   ├── dataset.py               # caching, dataset summaries, label grouping
│   ├── modeling.py              # preprocessing pipelines and classifiers
│   ├── evaluation.py            # metrics, grouped bootstrap, per-record reports
│   ├── plotting.py              # all publication figures
│   ├── pipeline.py              # command-line experiment runner
│   └── __main__.py              # `python -m bmsp_ecg`
├── scripts/
│   ├── check_assets.py          # SHA-256 manifest of raw WFDB files
│   └── build_documents.py       # Markdown → styled PDF (report + README)
├── tests/                       # pytest unit and synthetic-signal tests
├── data/
│   ├── README.md                # source, license, attribution, split rationale
│   └── mitdb/                   # raw data after download (not committed)
├── docs/
│   ├── course_design_report.md  # editable report source
│   └── references.bib           # BibTeX references
├── results/                     # generated from the reported run (committed)
│   ├── figures/                 # Figures 1–8 (PNG, 320 dpi)
│   ├── tables/                  # CSV metrics, predictions, data manifest
│   ├── model/                   # fitted model + model card
│   ├── test_metrics.json        # full held-out metrics + bootstrap CIs
│   ├── run_summary.json         # compact results summary
│   └── run_metadata.json        # seed, versions, hardware, protocol
├── Course_Design_Report.pdf
├── Code_Documentation_README.pdf
├── requirements.txt             # pinned direct dependencies
├── LICENSE                     # MIT license for code (data keep upstream terms)
└── CITATION.cff
```

> The fitted model and prediction tables are outputs of the exact reported run;
> the raw MIT-BIH signals are excluded from Git and downloaded on demand.

## 3. Dataset and Evaluation Protocol

The **MIT-BIH Arrhythmia Database v1.0.0** contains 48 approximately half-hour,
two-channel ambulatory ECG recordings from 47 subjects, digitized at **360 Hz**
with 11-bit resolution and expert beat annotations. Only the **MLII** lead is
used here. Record 114 stores MLII as its second channel; the loader selects it by
name.

### Subject-disjoint split

The analysis starts from the well-known inter-patient split of de Chazal et al.
(2004), excluding the four paced records **102, 104, 107, 217**. PhysioNet's
usage notes state that **records 201 and 202 are from the same subject**. Because
the conventional lists place 201 in DS1 and 202 in DS2, we moved **record 202
into DS1**. This pre-specified correction guarantees that no subject appears in
both development and evaluation:

- **DS1 (development, 23 records):** 101, 106, 108, 109, 112, 114, 115, 116,
  118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230, 202.
- **DS2 (held-out test, 21 records):** 100, 103, 105, 111, 113, 117, 121, 123,
  200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234.

### Labels and class grouping

AAMI EC57 symbols are grouped as N = `{N,L,R,e,j}`;
S = `{A,a,J,S}`; V = `{V,E}`; F = `{F}`; Q = `{/,f,Q}`. Q-class and non-beat
annotations are excluded. Following the **AAMI2** label variant used by
Llamedo and Martínez, fusion beats **F are merged into the ventricular-origin
class V**, because F has only 802 usable beats (0.8% of the data) and is
clinically a ventricular-origin fusion. The primary three-class target is thus
**N / S / V(=V∪F)**. The underlying fine-grained symbol remains in the
prediction tables for auditing.

| Target class | Meaning | DS1 usable beats | DS2 usable beats |
|---|---|---:|---:|
| N | Normal / bundle-branch-block beat | 47,909 | 42,180 |
| S | Supraventricular ectopic beat | 999 | 1,782 |
| V | Ventricular-origin: V + F | 4,222 | 3,588 |
| **Total** | | **53,130** | **47,550** |

Fine-label audit: N = 90,089, S = 2,781, V = 7,008, and F = 802 usable beats. Fusion contributes 415 beats to the DS1 V count and 387 to the DS2 V count.

## 4. Method Summary

1. **Acquisition and audit.** Download via WFDB; check all 48 records, units,
   leads, annotations and label mapping. Physical calibration is supplied by the
   WFDB reader (mV).
2. **Preprocessing.** Fourth-order Butterworth band-pass, **0.5–40 Hz**, applied
   with zero-phase `sosfiltfilt`. This suppresses baseline wander and
   high-frequency muscle noise without phase distortion.
3. **QRS detection.** A self-contained Pan–Tompkins-style detector: 5–15 Hz
   band-pass, five-point derivative, squaring, 150 ms moving-window integration,
   adaptive dual-threshold peak acceptance with 200 ms refractory period and
   1.66-running-RR search-back, then R-peak localization in the QRS band. It is
   evaluated against all annotated beats with a ±150 ms matching tolerance.
   **Reference R-peak annotations are used to segment beats for classification**,
   isolating beat classification from detection errors and following standard
   supervised beat-classification protocols.
4. **Beat segmentation.** Fixed window **[−250, +400) ms** around the annotated
   R peak, i.e. **234 samples** at 360 Hz. Beats lacking a complete window at a
   record boundary are dropped.
5. **Features (279 total).**
   - **Rhythm, 8 features:** previous/next RR, local median and SD of nearby RR,
     previous/next RR relative to local median, log next/previous ratio, and
     next minus previous RR. RR context is computed from every annotated beat
     (including Q) to preserve rhythm timing.
   - **Time/energy, 27 features:** R amplitude, mean, SD, min/max, peak-to-peak,
     RMS, energy, positive/negative/absolute area, skewness, kurtosis,
     zero-crossing rate, peak/trough timing, three slope features, and energy in
     eight QRS/P/T subwindows.
   - **Spectral, 10 features:** power fractions in 0.5–5, 5–10, 10–15, 15–25,
     25–40 Hz, log total power, spectral centroid, bandwidth, normalized
     entropy, and peak frequency from a Hann-windowed periodogram.
   - **Normalized waveform shape, 234 features:** each beat is z-normalized to
     zero mean and unit SD, retaining morphology independently of amplitude.
   Missing RR features at boundaries are median-imputed **inside each fold**;
   all scaling/imputation is fitted on training folds only.
6. **Class-imbalance strategy.** Candidate models use inverse-frequency weights
   `w_c = (N_N / N_c)^p`, with `p = 1` for balanced logistic regression and
   `p = 0.3` for the cost-sensitive boosting candidates. Random forest is
   unweighted. All candidates are judged primarily by **macro-F1**, not accuracy.
7. **Model development.** `StratifiedGroupKFold(n_splits=3, shuffle=True,
   random_state=2026)` on **DS1 only**, grouped by patient record. Candidate
   pipelines: logistic regression (PCA-20), random forest, HistGradientBoosting
   and LightGBM. The model with highest mean validation macro-F1 is refitted on
   all 53,130 DS1 beats.
8. **Held-out evaluation.** One frozen prediction pass on 47,550 DS2 beats.
   Report per-class precision/recall/F1/support/AUROC/AP, accuracy, balanced
   accuracy, macro-F1, weighted-F1, Cohen's κ, MCC, confusion matrix and 95%
   patient-cluster bootstrap confidence intervals (2,000 resamples).

Full details, equations, tables and discussion are in the companion
[Course Design Report](Course_Design_Report.pdf).

## 5. Environment

Reported run: **Python 3.14.7 on Windows 11 x64**, CPU only. Direct packages are
pinned in `requirements.txt` (NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2,
scikit-learn 1.10.0, LightGBM 4.7.0, WFDB 6.3.0, Matplotlib 3.11.2,
joblib 1.6.0). All random seeds are **2026**.

```powershell
# From the repository root (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux activation is `source .venv/bin/activate`. A C/C++ compiler is not
required on the pinned platforms with pre-built wheels.

## 6. Running the Experiment

```powershell
# 1) Download and checksum-verify all 48 records (~94 MB; idempotent)
python -m bmsp_ecg download --data-dir data/mitdb

# 2) Run the complete pipeline from raw signals to PDF-ready figures
python -m bmsp_ecg run --data-dir data/mitdb --output-dir results --seed 2026

# 3) Run the unit tests
python -m pytest -q

# 4) Optional: write SHA-256 hashes of the downloaded raw files
python scripts/check_assets.py --data-dir data/mitdb --out results/tables/data_manifest.csv

# 5) Optional: rebuild both PDF documents from Markdown
python scripts/build_documents.py
```

The single `run` command performs data validation, feature extraction, grouped CV,
final refitting, held-out testing, bootstrap CIs, figures and report tables. It
does **not** contact any server if the data are already present. A cached
feature table can shorten reruns:

```powershell
python -m bmsp_ecg run --data-dir data/mitdb --output-dir results --seed 2026 `
  --cache-file artifacts/cache/feature_dataset.joblib --reuse-features
```

The reported run (4 candidates × 3 patient-grouped folds, then one final fit and
prediction) took **about 5.5 min (332 s)** on this CPU. Peak memory is dominated by the
100,680 × 234 float32 waveform matrix (~94 MB). `scripts/build_documents.py`
needs a local Chrome/Chromium/Edge executable; it renders print-quality PDFs and
adds running headers, page numbers and document metadata.

## 7. Outputs and How to Read Them

| Path | Contents |
|---|---|
| `results/tables/dataset_distribution.csv` | Target-class counts and percentages by split |
| `results/tables/fine_to_primary_label_mapping.csv` | Usable N/S/V/F counts and mapping to primary targets |
| `results/tables/qrs_detection_per_record.csv` | TP/FP/FN, sensitivity, PPV, F1, timing error for all 44 records |
| `results/tables/qrs_detection_summary.csv` | DS1, DS2 and pooled detection performance |
| `results/tables/cv_fold_metrics.csv` | Every candidate × fold validation metric, support and fit time |
| `results/tables/cv_model_comparison.csv` | Mean ± SD across patient-grouped folds; ranked |
| `results/tables/test_per_class_metrics.csv` | Held-out precision, recall, F1, support, AUROC, AP |
| `results/tables/test_confusion_matrix.csv` | Raw held-out confusion counts (rows = true N,S,V) |
| `results/tables/test_predictions.csv.gz` | Beat-level DS2 predictions, probabilities, symbols, timestamps |
| `results/tables/test_per_record_metrics.csv` | Accuracy and macro-F1 for each held-out patient |
| `results/tables/feature_importance.csv` | Final-model impurity importance for all input features |
| `results/figures/fig01…fig08_*.png` | Pipeline, ECG example, distributions, morphology, CV, confusion, ROC/PR, importance |
| `results/model/final_model.joblib` | Fitted preprocessor + classifier pipeline |
| `results/model/model_card.json` | Selected candidate, seed, counts, CV/test summary |
| `results/test_metrics.json` | Complete held-out metric dictionary and cluster-bootstrap CIs |
| `results/run_metadata.json` | Environment, versions, timestamp and protocol constants |
| `results/run_summary.json` | Compact machine-readable run summary |

**Test predictions** include `record_id`, `sample`, `rr_time_s`, `mitbih_symbol`
(fine annotation), `aami_class` (fine N/S/V/F), `true_class` (primary N/S/V),
`predicted_class`, and `prob_N`, `prob_S`, `prob_V`. Example row inspection:

```python
import pandas as pd
p = pd.read_csv("results/tables/test_predictions.csv.gz")
print(p.groupby("true_class")["predicted_class"].value_counts())
print(pd.crosstab(p.true_class, p.predicted_class, normalize="index").round(3))
```

## 8. Reproducibility, Leakage Control and Checks

- **Fixed split before modelling:** DS1/DS2 are record lists in `bmsp_ecg/data.py`;
  `validate_protocol()` asserts 23+21+4=48 unique records, disjointness, and
  keeps records 201 and 202 together.
- **Patient-grouped CV:** no record contributes to both fit and validation in any
  fold. Fold composition is determined only from DS1 labels/groups.
- **No test leakage:** preprocessing statistics (median imputer, scaler, PCA when
  used) live inside each pipeline and are estimated on that fold's training
  beats; DS2 is used only once after model selection. No threshold tuning was
  performed on DS2.
- **Single final model:** the highest mean validation macro-F1 candidate is
  refitted on all DS1 records with the same hyperparameters and random seed.
- **Determinism:** all random generators use seed 2026. Exact results may vary at
  floating-point precision across hardware/BLAS versions.
- **Audit trail:** `results/run_metadata.json` records package versions,
  hardware and time; `data_manifest.csv` records SHA-256 hashes of raw files.

## 9. Tests

```powershell
python -m pytest -q
```

Expected: **9 passed**. Tests cover the patient-disjoint protocol, AAMI symbol
mapping, fusion-only target grouping, band-pass DC/high-frequency suppression,
beat-window boundaries, RR feature timing, one-to-one peak matching, synthetic
QRS detection, perfect-classification metrics and record-cluster bootstrap.

## 10. Assignment Requirement Mapping

| Assignment requirement | Where satisfied |
|---|---|
| One public biomedical signal dataset | MIT-BIH Arrhythmia v1.0.0, MLII lead; `data/README.md` |
| Complete pipeline: acquisition knowledge → preprocessing → features → classification/analysis | `bmsp_ecg/data.py` → `preprocessing.py` → `detection.py/features.py` → `modeling.py/pipeline.py`; report Sections 3–5 |
| Clear research question | Subject-disjoint single-lead three-class beat classification; report Section 1 |
| Individual work | Single-author project; no group contributions |
| Reproducible code pushed to public GitHub with README | This repository; public URL in report and cover |
| Report cover: course, name, student ID, project title, date | Course Design Report page 1 (personal fields withheld in the public copy; identified copy submitted privately) |
| Entirely English | Report, README, code, figure labels and slides in English |
| TWO PDFs: course design report + code documentation/README | Root PDFs listed at top |
| GitHub link inside report | Course Design Report, Data and Code Availability and reference URL |
| QRS detection suggestion | Full Pan–Tompkins-style implementation with per-record detection benchmark |
| 0.5–40 Hz band-pass before features | `preprocessing.bandpass_filter`; report Section 4.2 |
| Class imbalance: report F1 and consider resampling/reweighting | Per-class F1, macro-F1, cost-sensitive candidates; report Sections 4.6/5; discussion of limitations |

## 11. Design Decisions and Practical Notes

- **Why not only accuracy?** N comprises 89.5% of usable beats. A trivial
  all-N classifier would appear highly accurate while missing every ectopic beat;
  therefore macro-F1, per-class recall and balanced accuracy are emphasized.
- **Why merge F into V?** Fusion beats are rare and morphologically intermediate
  between N and V. AAMI2 merging is established in the literature and avoids a
  near-empty fourth class; the fine label is retained in outputs.
- **Why single lead?** A portable single-lead pipeline is simpler and clinically
  attractive. It is also a real limitation: right-sided leads can help identify
  some ventricular patterns and are not used here.
- **Why classical models?** Hand-crafted timing/energy/spectral features are
  transparent and feasible on a CPU. The project does not claim that they
  outperform modern deep architectures.
- **Raw data not committed:** the public database is 94 MB and governed by its
  own license; `download` reproduces it and checks upstream checksums.

## 12. Attribution and License

Code and original documentation: MIT License © 2026 Course Project Author. The MIT license
does not override the terms of the MIT-BIH data (Open Data Commons Attribution
License v1.0). Please cite Moody & Mark (2001, 2005) and Goldberger et al. (2000)
when using the database; ready-to-use reference entries are in
`docs/references.bib`.

Repository URL: **https://github.com/ChaosCyan/bmsp-ecg-arrhythmia**
