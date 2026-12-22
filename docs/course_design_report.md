<section class="cover">
  <div class="band"></div>
  <div class="kicker">COURSE PROJECT  ·  FINAL REPORT</div>
  <div class="course">Biomedical Signal Processing · Fall 2026</div>
  <h1 class="title">Interpretable Single-Lead ECG Arrhythmia Classification</h1>
  <div class="subtitle">A subject-disjoint, reproducible benchmark on the MIT-BIH Arrhythmia Database</div>
  <div class="rule"></div>
  <div class="doctype">COURSE DESIGN REPORT</div>
  <table class="meta">
    <tr><td class="k">Course</td><td class="v">Biomedical Signal Processing · Fall 2026</td></tr>
    <tr><td class="k">Student</td><td class="v">Anonymous course project author</td></tr>
    <tr><td class="k">Student ID</td><td class="v">withheld in public release</td></tr>
    <tr><td class="k">Instructor</td><td class="v">Dr. DUAN Fang · Huaqiao University</td></tr>
    <tr><td class="k">Date</td><td class="v">22 December 2026</td></tr>
  </table>
  <div class="foot"><span>Course Design Report</span><span>Huaqiao University · Biomedical Signal Processing · Fall 2026</span></div>
</section>

<div class="abstract">

<h2>Abstract</h2>

<p>Beat-level arrhythmia classification is a canonical biomedical signal-processing task, yet high accuracy on strongly imbalanced ECG data can conceal poor recognition of ectopic beats. This project developed and evaluated an interpretable, single-lead pipeline on the MIT-BIH Arrhythmia Database. Forty-four non-paced records were divided into subject-disjoint development (23 records) and held-out test (21 records) sets; records 201 and 202, documented as originating from the same subject, were kept together. A zero-phase 0.5–40 Hz Butterworth filter, a self-contained Pan–Tompkins-style QRS detector, and 279 interpretable rhythm, time/energy, spectral, and normalized-waveform features were implemented. Four classifiers were compared using three-fold patient-grouped cross-validation on the development set, with macro-F1 as the primary criterion. An unweighted random forest achieved the highest mean validation macro-F1 (0.615) and was frozen for a single evaluation on 47,550 held-out beats. Test accuracy was <strong>92.85%</strong>, but balanced accuracy was <strong>62.91%</strong> and macro-F1 was <strong>0.629</strong>. Class-specific F1 was 0.961 for normal beats, 0.119 for supraventricular ectopic beats, and 0.807 for ventricular-origin beats. The independent QRS detector achieved 99.31% pooled sensitivity and 99.39% positive predictive value across all 44 records. The contrast between accuracy and class-specific performance demonstrates why subject-disjoint evaluation, per-class metrics, and guarded claims are essential for clinically meaningful ECG analysis.</p>

<div class="keywords"><b>Keywords:</b> biomedical signal processing · electrocardiography · MIT-BIH · arrhythmia classification · subject-disjoint validation · macro-F1 · reproducibility</div>

</div>

<div class="toc-title">Contents</div>
<div class="toc">
  <div><span>1. Introduction</span><span class="pg">3</span></div>
  <div><span>2. Background and Related Work</span><span class="pg">4</span></div>
  <div><span>3. Data</span><span class="pg">5</span></div>
  <div><span>4. Methodology</span><span class="pg">7</span></div>
  <div><span>5. Results</span><span class="pg">9</span></div>
  <div><span>6. Discussion</span><span class="pg">15</span></div>
  <div><span>7. Conclusion</span><span class="pg">17</span></div>
  <div><span>Data and Code Availability</span><span class="pg">18</span></div>
  <div><span>References</span><span class="pg">19</span></div>
  <div><span>Appendix A. Held-Out Results by Record</span><span class="pg">20</span></div>
</div>

<div class="page-break"></div>

## 1. Introduction

### 1.1 Context and motivation

The electrocardiogram (ECG) records the heart's electrical activity as a
surface signal whose waveform reflects successive phases of atrial and
ventricular activation. Because a heartbeat's timing and morphology carry
diagnostic information, automated beat characterization has become a central
application of biomedical signal processing. The MIT-BIH Arrhythmia Database
provides a widely used, expert-annotated benchmark for developing and
comparing such methods [1,2].

In practice, clinically relevant ectopic beats are much less frequent than
normal beats. An algorithm can therefore appear excellent in overall accuracy
while systematically failing on the minority classes that motivate its use.
For example, in our held-out data, normal beats represent 88.71% of all beats.
A classifier that never predicts an arrhythmia would still obtain 88.71%
accuracy, yet it would have zero utility for detection. This gap between
overall accuracy and minority-class performance is the central methodological
concern of this project.

### 1.2 Research question and objectives

The project addresses a clear, testable question:

<div class="callout">
<b>Research question.</b> Using only the MLII lead and beat-level reference annotations, how well can a fixed, interpretable feature-based pipeline distinguish normal (N), supraventricular ectopic (S), and ventricular-origin (V, including fusion) beats in patients who were completely unseen during model development?
</div>

The objectives were to: (i) acquire and critically audit a public ECG dataset;
(ii) implement every stage from filtering and QRS detection through feature
extraction and classification; (iii) compare several classifiers under a
leakage-controlled, patient-grouped protocol; (iv) report discrimination and
class-specific error in a way that exposes rather than hides imbalance; and
(v) make the complete analysis reproducible from a public repository.

### 1.3 Contributions

This report makes five concrete contributions.

1. **A complete signal-processing implementation.** Every algorithm is
   self-contained in Python rather than delegated to an end-to-end black-box
   model. This includes a vectorized Pan–Tompkins-style QRS detector [3] and
   an explicit feature vocabulary spanning rhythm, morphology, and spectrum.

2. **A strict subject-disjoint protocol.** The analysis begins from the
   widely used inter-patient split of de Chazal et al. [4]. During data audit
   we noticed that the standard lists place records 201 and 202 on opposite
   sides even though PhysioNet documents them as originating from the same
   subject [2]. We moved record 202 into the development set before modeling,
   ensuring that no subject appears in both partitions.

3. **An emphasis on calibrated scientific claims rather than a single score.**
   The primary model-selection criterion is macro-F1. We additionally report
   balanced accuracy, per-class precision/recall/F1, AUROC, average precision,
   Cohen's κ, MCC, a confusion matrix, patient-cluster bootstrap intervals,
   and per-record metrics.

4. **A negative but informative result on supraventricular ectopy.** The
   selected model performs well for normal and ventricular-origin beats but
   recognizes only 7.74% of held-out S beats. This result is analyzed rather
   than concealed; it illustrates the difficulty of generalization across
   patients and the danger of judging a classifier by accuracy alone.

5. **Reproducible engineering artifacts.** The repository contains the code,
   pinned dependencies, tests, deterministic seeds, model card, machine-readable
   metrics, raw-data hashes, figures, and the two required PDF documents.

## 2. Background and Related Work

### 2.1 ECG beats and the AAMI convention

A normal sinus beat begins with a P wave, continues through a narrow QRS
complex reflecting rapid ventricular depolarization, and ends with a T wave
reflecting repolarization. Ectopic beats arise from aberrant impulse formation
or conduction. They may originate above the ventricles (supraventricular
ectopy, typically narrow QRS similar to a normal beat) or within the ventricles
(ventricular ectopy, typically wide and morphologically abnormal). Fusion
beats occur when ventricular activation results from both a supraventricular
impulse and an ectopic ventricular focus, producing an intermediate waveform.

To harmonize annotation symbols across databases, ANSI/AAMI EC57 groups
MIT-BIH beat annotations into N (normal or bundle-branch block), S
(supraventricular ectopic), V (ventricular ectopic), F (fusion), and Q
(unknown or paced) [5]. This grouping is used here, with one clearly specified
simplification described in Section 3.3.

### 2.2 QRS detection and classical beat classification

The Pan–Tompkins algorithm remains a canonical QRS detector: band-pass
filtering enhances the QRS slope, differentiation measures steepness, squaring
makes the signal positive and emphasizes large slopes, moving-window
integration summarizes local energy, and adaptive thresholds separate signal
from noise [3]. We implemented these stages to make QRS detection a tested
component rather than an assumed preprocessing detail.

For classification, de Chazal et al. combined ECG morphology with heartbeat
interval features and evaluated patient-independent heartbeat classification
[4]. Their work established that both waveform shape and rhythm context matter:
atrial or premature beats can share a near-normal QRS shape but occur early,
whereas ventricular beats have abnormal shape and often a different coupling
interval. Our feature design follows this dual logic. Random forests [6] and
gradient-boosted decision trees such as LightGBM [7] can capture nonlinear
interactions among such features while remaining practical on CPU-only
hardware.

### 2.3 Fusion beats and the AAMI2 grouping

The strict AAMI convention treats fusion (F) as a separate fifth class. Fusion
beats are scarce and intermediate between normal and ventricular morphology,
so a fourth target with very few examples produces unstable estimates and
dominates macro-averaged scores. Llamedo and Martínez proposed the AAMI2
variant, which merges fusion and ventricular beats into a single
ventricular-origin class [8]. We adopt that grouping as the primary task. This
is a pre-specified modeling choice based on the physiological ventricular
contribution to fusion, not a post-hoc relabeling after seeing test results.
The original fine label is preserved in every prediction export.

## 3. Data

### 3.1 Source and acquisition understanding

The **MIT-BIH Arrhythmia Database, version 1.0.0** was obtained from PhysioNet
[1,2,9]. It contains 48 approximately half-hour, two-channel ambulatory ECG
recordings from 47 subjects, digitized at 360 samples/s per channel with
11-bit resolution over a 10 mV range. Each record has expert beat annotations.
All 48 records and their `.dat`, `.hea`, and `.atr` files were downloaded and
verified through the WFDB package; the raw signal for each record was converted
to physical millivolts by the WFDB reader.

Only one lead is analyzed: the modified limb lead II (**MLII**). Record 114
stores MLII as its second channel, so the loader selects the channel by signal
name rather than assuming the first channel. One signal per record is retained
to keep the pipeline deployable with a single lead and to make the
generalization problem explicit.

### 3.2 Subject-disjoint partition

Four records with paced rhythm (102, 104, 107, 217) were excluded before
partitioning. The beginning point was the conventional DS1/DS2 inter-patient
split [4], but that list puts record 201 in DS1 and record 202 in DS2.
PhysioNet's usage notes explicitly state that these two recordings originate
from the **same subject** and should be assigned to the same partition [2].
We therefore moved record 202 from DS2 into DS1. The resulting split is:

| Partition | Role | Records |
|---|---|---:|
| **DS1** | Development: grouped CV, model selection, final fit | **23** |
| **DS2** | Locked held-out test: one final evaluation | **21** |
| Excluded | Paced rhythm | 4 |

DS1 contains records 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230, and 202. DS2 contains
records 100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219,
221, 222, 228, 231, 232, 233, and 234. `validate_protocol()` enforces 23 + 21 +
4 = 48 unique records, disjointness, and co-location of 201 and 202.

### 3.3 Annotation grouping and class distribution

The MIT-BIH symbols were mapped to AAMI groups as shown in Table 1. Q-class and
non-beat annotations were excluded. The primary target merges fine F into V;
all other mappings are unchanged. After excluding beats without a complete
segmentation window at record edges (38 beats), **100,680 usable beats**
remained: 53,130 from DS1 and 47,550 from DS2. Counting only complete beats,
the fine-level F total is 802; the small difference from the all-annotation
count is due to edge exclusion.

<p class="table-caption"><b>Table 1.</b> Label mapping and usable beats by partition. Fine labels are those produced by AAMI grouping; the primary target merges F into V.</p>

| Fine label | MIT-BIH symbols | Primary target | DS1 beats | DS2 beats | Total |
|---|---|---|---:|---:|---:|
| N | N, L, R, e, j | N | 47,909 | 42,180 | 90,089 |
| S | A, a, J, S | S | 999 | 1,782 | 2,781 |
| V | V, E | V | 3,807 | 3,201 | 7,008 |
| F | F | **V** | 415 | 387 | 802 |
| **Primary total** | | **N / S / V** | **53,130** | **47,550** | **100,680** |

The imbalance is substantial and differs between partitions. In DS1, N/S/V
account for 90.17% / 1.88% / 7.95%; in DS2 they account for 88.71% / 3.75% /
7.55%. The higher S proportion in the held-out set reflects patient-level
heterogeneity: a few patients contribute many supraventricular beats, whereas
most patients contribute almost none. This makes patient-grouped evaluation
both more realistic and more variable than random beat-level splitting.

<figure><img src="../results/figures/fig01_pipeline_overview.png" alt="Figure 1. Overview of the six-stage workflow. Model development is performed entirely on DS1; DS2 is touched only by the final frozen model for testing."><figcaption><b>Figure 1.</b> Overview of the six-stage, subject-disjoint workflow. QRS detection is benchmarked separately; reference annotations locate beats for classification so that the two tasks are not conflated.</figcaption></figure>

<div class="page-break"></div>

## 4. Methodology

### 4.1 Preprocessing

Each raw MLII signal is passed through a fourth-order Butterworth band-pass
filter with cutoffs **0.5 Hz and 40 Hz**. The filter is applied in
second-order sections using forward–backward filtering (`sosfiltfilt`), which
is zero-phase and therefore does not shift R-peak timing. The high-pass edge
suppresses baseline wander caused by respiration and electrode motion; the
low-pass edge attenuates muscle noise and power-line-frequency components while
retaining the clinically informative QRS and T-wave morphology. No record- or
beat-specific manual cleaning is performed.

### 4.2 QRS detection and its separate evaluation

A self-contained Pan–Tompkins-style detector [3] is run on every record:

1. the already preprocessed signal is additionally band-passed at **5–15 Hz**
   (third-order, zero-phase) to emphasize QRS slopes;
2. a five-point derivative is applied;
3. the derivative is squared;
4. a **150 ms** moving average integrates local energy;
5. candidate local maxima separated by a **200 ms** refractory period are
   classified by running signal/noise peak estimates (`SPKI`, `NPKI`) with
   threshold `NPKI + 0.25(SPKI − NPKI)` and exponential update factor 0.125;
6. if no peak is accepted for **1.66 × running mean RR**, a search-back step
   revisits skipped candidates above 0.30 × the current threshold;
7. each accepted event is localized to the maximum absolute 5–15 Hz amplitude
   within ±100 ms.

Detection is evaluated against **all** annotated beats (including Q-class
beats) by greedy one-to-one matching within ±150 ms. Pooled true positive (TP),
false positive (FP), false negative (FN), sensitivity `TP/(TP+FN)`, positive
predictive value `TP/(TP+FP)`, and F1 are reported. Timing error is the
TP-weighted absolute difference between detected and reference positions.

**Important separation of tasks.** The detector is a required signal-processing
component and is benchmarked above. For the classification experiment,
however, beat windows are centered on the reference R-peak annotations. This
is standard in supervised beat-classification studies and isolates label
prediction from detection errors; a fully end-to-end deployed detector would
add its own misses to downstream error and is left to future work.

### 4.3 Beat segmentation

For every annotated beat, a fixed window of **[−250 ms, +400 ms)** around the
R-peak sample is extracted from the 0.5–40 Hz filtered signal. At 360 Hz this
yields `90 + 144 = 234` samples, with sample index 90 at time zero. The early
part preserves pre-QRS/atrial information; the post-R part preserves the
QRS offset, ST segment, and T wave. Beats within 250 ms of the start or 400 ms
of the end of a record are discarded (38 beats). Adjacent beat windows may
overlap in time; each beat is an independent pattern and overlapping windows
do not share labels across patients.

### 4.4 Feature extraction

The feature representation contains **279 inputs** in four families, listed in
Table 2. All are computed directly from the band-passed single-lead signal or
its annotation timing.

<p class="table-caption"><b>Table 2.</b> Feature families. Counts total 279 numeric inputs per beat before within-fold preprocessing.</p>

| Family | Count | Representative descriptors |
|---|---:|---|
| Rhythm / RR timing | 8 | previous and next RR; local median and SD of RR; each interval relative to local median; log next/previous ratio; next minus previous RR |
| Time and energy | 27 | R amplitude, mean, SD, min/max, peak-to-peak, RMS, energy, signed areas, skewness, kurtosis, zero crossings, peak/trough timing, three slopes, energy in eight subwindows |
| Spectral | 10 | power fractions in five bands from 0.5–40 Hz, log total power, centroid, bandwidth, normalized entropy, peak frequency |
| Normalized waveform shape | 234 | every sample of the per-beat z-normalized 650 ms complex |

The **rhythm features** are calculated from consecutive annotated R positions
before excluding Q beats, so an excluded intervening annotated beat does not
distort timing. The local median and SD use up to five RR intervals centered
on the beat. At record edges the unavailable previous or next interval yields
missing values (31 beats for previous, 19 for next); these are imputed by the
training-fold median inside the model pipeline.

The **time/energy features** summarize amplitude and shape complexity. The
eight subwindow energies cover early pre-QRS (−250 to −150 ms), late pre-QRS
(−150 to −70 ms), QRS onset (−70 to −20 ms), QRS peak region (−20 to 30 ms),
QRS offset (30 to 80 ms), ST (80 to 150 ms), T wave (150 to 250 ms), and late
diastole (250 to 400 ms). Body-surface amplitudes depend on electrode
placement and patient habitus; both absolute and shape-normalized descriptors
are therefore supplied.

The **spectral features** use a Hann-windowed, mean-detrended periodogram over
0.5–40 Hz. Let `P(f)` be power at frequency `f` and `p(f)=P(f)/ΣP`; then
spectral centroid is `Σ f p(f)`, bandwidth is the SD of frequency under `p`,
and entropy is `−Σ p(f) log₂ p(f)` normalized by `log₂ N_f`. Narrow QRS
complexes concentrate energy at higher frequencies than wide ventricular or
fusion complexes, motivating these descriptors.

Finally, each 234-sample beat `x` is transformed to
`z = (x − mean(x)) / (SD(x) + 10⁻⁸)`. These **234 normalized shape samples**
retain timing and polarity patterns without letting a large R amplitude
dominate. For tree models they are used directly as ordered features
(279 total). For the logistic-regression baseline, the 234 shape columns are
standardized and compressed by principal component analysis to 20 orthogonal
components inside each training fold; the score components and handcrafted
features are then classified. Every imputer, scaler, and PCA is fitted only on
its training fold.

### 4.5 Candidate classifiers and class weighting

Four candidate pipelines span linear, bagging, and boosting families (Table 3).
To examine the trade-off between overall accuracy and minority recall,
inverse-frequency class weights were defined as

<div class="eq">w<sub>c</sub> = (N<sub>N</sub> / N<sub>c</sub>)<sup>p</sup>,&nbsp;&nbsp; c ∈ {N,S,V},</div>

so the normal class has weight 1 and rarer classes receive larger weight.
Setting `p = 1` gives inverse-frequency balancing for logistic regression;
`p = 0.3` gives a softer cost-sensitive emphasis for the two boosted-tree
candidates. Random forest is deliberately unweighted. This design lets the
data decide, through DS1-only cross-validation, whether explicit reweighting
improves patient-averaged performance.

<p class="table-caption"><b>Table 3.</b> Candidate models. All are fitted inside the same training-fold preprocessing pipeline with random seed 2026.</p>

| Candidate | Input representation | Key hyperparameters | Imbalance weighting |
|---|---|---|---|
| Logistic regression | 45 handcrafted + 20 shape PCs | L2 penalty, C = 1, L-BFGS, max 3,000 iterations | balanced (`p = 1`) |
| Random forest | 45 + 234 shape = 279 | 500 trees, Gini impurity, `max_features = √p`, fully grown trees | none |
| HistGradientBoosting | 279 | 300 iterations, learning rate 0.08, 31 leaves, L2 = 1.0, no early stopping | `p = 0.3` |
| LightGBM | 279 | 500 trees, learning rate 0.05, 15 leaves, 80% row/column subsampling, L2 = 1.0 | `p = 0.3` |

### 4.6 Leakage-controlled model selection and statistical analysis

Model development used **DS1 only**. `StratifiedGroupKFold` with three folds,
shuffling, and random state 2026 created folds that (i) approximately preserve
class proportions and (ii) assign each patient record wholly to one validation
fold. Each candidate was trained three times on the corresponding training
folds and scored on the held-out fold. The primary selection metric was mean
validation **macro-F1**:

<div class="eq">macro-F1 = (1/C) Σ<sub>c=1…C</sub> 2TP<sub>c</sub> / (2TP<sub>c</sub> + FP<sub>c</sub> + FN<sub>c</sub>),&nbsp;&nbsp; C = 3.</div>

Accuracy, balanced accuracy (mean per-class recall), weighted F1, class-specific
F1, and macro one-vs-rest AUROC were secondary descriptors. The highest
mean-macro-F1 candidate was refitted on all 53,130 DS1 beats with the same
seed and hyperparameters. That frozen model was applied **once** to DS2.

Held-out evaluation reports confusion counts, precision, recall, F1, support,
one-vs-rest AUROC, and average precision (AP). Overall metrics include accuracy,
balanced accuracy, macro-F1, weighted F1, Cohen's κ, MCC, and macro AUROC. To
reflect uncertainty across patients rather than treating beats as independent,
95% confidence intervals were obtained by a **record-cluster bootstrap**:
2,000 resamples of the 21 held-out records with replacement, recomputing the
pooled accuracy and macro-F1 from summed confusion counts each time. Finally,
random-forest impurity importance (mean decrease in Gini impurity, normalized
to sum to one) was used for descriptive interpretation of the fitted model.

## 5. Results

### 5.1 QRS detection benchmark

Across all 44 protocol records, 100,733 annotated beats were matched against
100,655 detected QRS events (Table 4). The pooled detector obtained
**sensitivity 99.31%**, **PPV 99.39%**, and **F1 99.35%**, with a TP-weighted
mean absolute localization error of **3.35 ms**. Performance was similarly high
in DS1 and DS2. The lowest per-record sensitivity was 90.16% in record 228,
where integrated QRS amplitude varied strongly; 41 of 44 records exceeded 98%.

<p class="table-caption"><b>Table 4.</b> Pan–Tompkins-style QRS detection against all annotated beats, tolerance ±150 ms. Timing error is weighted by each record's TP count.</p>

| Partition | Records | Reference beats | TP | FP | FN | Sensitivity | PPV | F1 | Mean abs. timing error (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DS1 (development) | 23 | 53,157 | 52,846 | 544 | 311 | 99.41% | 98.98% | 0.9920 | 4.13 |
| DS2 (held-out) | 21 | 47,576 | 47,192 | 73 | 384 | 99.19% | 99.85% | 0.9952 | 2.47 |
| **All** | **44** | **100,733** | **100,038** | **617** | **695** | **99.31%** | **99.39%** | **99.35%** | **3.35** |

<figure><img src="../results/figures/fig02_ecg_example.png" alt="Figure 2. Raw and filtered MLII from held-out record 213 over a 10-second difficult segment. Markers show reference N, V and fusion beats; black ticks show detected QRS locations."><figcaption><b>Figure 2.</b> Illustrative held-out ECG (record 213). The top trace is raw MLII; the bottom trace is the 0.5–40 Hz filtered signal. Reference beat annotations are shown before F→V merging so that the original fusion label remains visible. The detector localizes the QRS complexes despite marked ventricular ectopy.</figcaption></figure>

### 5.2 Class distribution and morphology

Figure 3 shows the counts on a log scale and relative composition. The dominant
N class outnumbers S by roughly 48:1 in DS1 and V by roughly 11:1. Figure 4
displays median z-normalized morphology with 25–75% envelopes. Normal beats
have a narrow, high-amplitude QRS pattern; S beats are typically close to N;
ventricular ectopic beats are broader with large slow components; fusion beats
(dashed) have an intermediate morphology. The overlap between S and N in shape
space anticipates the low S recall reported below, while the distinctness of V
supports the much stronger V performance.

<figure><img src="../results/figures/fig03_class_distribution.png" alt="Figure 3. Usable-beat counts by class and partition on a logarithmic axis, with relative class composition."><figcaption><b>Figure 3.</b> Class counts (left, log scale) and within-partition proportions (right). The held-out set has a higher S share than development data, reflecting patient-level heterogeneity.</figcaption></figure>

<figure><img src="../results/figures/fig04_beat_morphology.png" alt="Figure 4. Median per-beat normalized morphology for N, S, V, and F beats with 25–75% envelopes. F is displayed separately to illustrate why it is merged into V."><figcaption><b>Figure 4.</b> Median normalized waveform shapes on the common −250 to +400 ms grid. QRS region shading is approximate. Fusion beats (dashed) are intermediate between normal and ventricular patterns.</figcaption></figure>

### 5.3 Patient-grouped model selection

Table 5 and Figure 5 summarize cross-validation on DS1. The unweighted random
forest achieved the highest mean macro-F1 (**0.615 ± 0.148**), followed by
HistGradientBoosting (0.607 ± 0.122), LightGBM (0.602 ± 0.114), and balanced
logistic regression (0.546 ± 0.220). Mean accuracy was higher for random forest
(0.901) than either boosted model (0.884 and 0.887). Macro-F1 varied
substantially across folds for every model, with SD around 0.11–0.22, because
only three validation folds are available and rare S beats cluster in a few
patients. The ordering of models is therefore best read as descriptive
evidence on this fixed protocol rather than a precise ranking.

<p class="table-caption"><b>Table 5.</b> Mean ± SD across three patient-grouped DS1 validation folds. RF = random forest; HGB = HistGradientBoosting; LGBM = LightGBM; LR = logistic regression.</p>

| Candidate | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 | N F1 | S F1 | V F1 | Macro AUROC | Fit (s/fold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RF (selected)** | **0.901 ± 0.049** | 0.670 ± 0.096 | **0.615 ± 0.148** | 0.912 ± 0.034 | 0.947 | 0.269 | 0.630 | 0.919 | 47.5 |
| HGB (`p=0.3`) | 0.884 ± 0.066 | **0.672 ± 0.063** | 0.607 ± 0.122 | 0.900 ± 0.044 | 0.937 | 0.278 | 0.606 | 0.926 | 22.1 |
| LightGBM (`p=0.3`) | 0.887 ± 0.064 | 0.668 ± 0.060 | 0.602 ± 0.114 | 0.902 ± 0.042 | 0.939 | 0.253 | 0.613 | 0.927 | 9.1 |
| Logistic regression (PCA, balanced) | 0.776 ± 0.168 | 0.660 ± 0.137 | 0.546 ± 0.220 | 0.826 ± 0.121 | 0.865 | 0.304 | 0.470 | 0.797 | 5.0 |

<figure><img src="../results/figures/fig05_cv_model_selection.png" alt="Figure 5. Patient-grouped validation macro-F1 for the four candidates. Bars show fold means, whiskers SD, dots individual folds."><figcaption><b>Figure 5.</b> DS1-only model selection. Random forest has the highest mean macro-F1; dots reveal large fold-to-fold variance that a single mean would hide.</figcaption></figure>

The cost-sensitive HGB and LightGBM models had slightly higher balanced accuracy
and macro AUROC than RF but lower overall accuracy. Importantly, explicit
inverse-frequency weighting did not yield a decisive macro-F1 advantage over
the unweighted forest. Logistic regression's high variance across folds and
lower mean macro-F1 illustrate the limitation of a linear boundary over this
compact PCA representation. By the pre-specified rule, the unweighted RF was
refitted on all DS1 beats and evaluated once on DS2.

### 5.4 Held-out test performance

The final model achieved **92.85% accuracy** on 47,550 held-out beats from 21
patients, with **macro-F1 0.629**, **balanced accuracy 62.91%**, weighted F1
0.918, Cohen's κ 0.620, MCC 0.625, and macro one-vs-rest AUROC 0.855 (Table 6,
Figure 6). The 95% patient-cluster bootstrap confidence interval was
[0.856, 0.975] for accuracy and [0.552, 0.773] for macro-F1. These wide
intervals emphasize that performance differs by patient and that beat-level
resampling would produce misleadingly narrow uncertainty estimates.

<p class="table-caption"><b>Table 6.</b> Held-out DS2 performance of the frozen random forest. Support is the number of true beats; P/R/F1 are one-vs-rest for each class. Macro averages are unweighted across N, S, V.</p>

| Class | Precision | Recall (sensitivity) | F1 | Support | AUROC (OvR) | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| N — normal | 0.950 | 0.972 | **0.961** | 42,180 | 0.903 | 0.984 |
| S — supraventricular ectopic | 0.261 | 0.077 | **0.119** | 1,782 | 0.683 | 0.133 |
| V — ventricular-origin (V∪F) | 0.778 | 0.838 | **0.807** | 3,588 | 0.979 | 0.895 |
| **Macro average** | **0.663** | **0.629** | **0.629** | **47,550** | **0.855** | — |

<figure><img src="../results/figures/fig06_test_confusion_matrix.png" alt="Figure 6. Row-normalized held-out confusion matrix with raw counts. Values on diagonal are correct predictions."><figcaption><b>Figure 6.</b> DS2 confusion matrix. Each cell shows the raw count and row-normalized percentage. True classes are rows; predicted classes are columns. Most remaining errors are S beats predicted as N and V beats predicted as N.</figcaption></figure>

The raw confusion matrix makes the imbalance problem explicit:

| True class → predicted | N | S | V | Total |
|---|---:|---:|---:|---:|
| N | **41,004** | 373 | 803 | 42,180 |
| S | 1,589 | **138** | 55 | 1,782 |
| V | 565 | 17 | **3,006** | 3,588 |

- **N:** high precision and recall (0.950 / 0.972); only 1,176 of 42,180 normal
  beats are misclassified, mostly as V (803).
- **S:** only 138 of 1,782 supraventricular ectopic beats are detected
  (sensitivity **7.74%**). A total of 1,589 S beats are called N and 55 are
  called V. Precision is 26.14%, F1 0.119, and AP 0.133. The model therefore
  performs poorly as an S screening tool, despite its high overall accuracy.
  Errors are highly concentrated: record 232 alone supplies 1,382 of the 1,782
  S beats and 1,356 of the 1,589 S→N errors. Its per-record accuracy is only
  22.42%. Excluding record 232, S recall across the remaining 400 S beats
  would be 34.0%, still modest but far above 7.74%.
- **V:** 3,006 of 3,588 ventricular-origin beats are detected (recall 83.78%),
  with precision 77.80% and F1 0.807. Of 3,864 alarms, 858 are false positives
  (803 normal + 55 S). AP is 0.895, showing good ranking ability rare-class
  detection.

<figure><img src="../results/figures/fig07_roc_pr_curves.png" alt="Figure 7. One-vs-rest ROC curves and precision-recall curves on held-out DS2 for each class."><figcaption><b>Figure 7.</b> ROC (left) and precision–recall (right) curves illustrate class-wise ranking performance. S discrimination is weak (AUROC 0.683; AP 0.133), whereas V ranking is strong (AUROC 0.979; AP 0.895).</figcaption></figure>

### 5.5 What the final model uses

The fitted random forest's impurity importance is summarized in Figure 8 and
the complete ranking is in `results/tables/feature_importance.csv`. The most
heavily used inputs are **T-wave energy** (4.49% of total importance),
**amplitude kurtosis** (4.42%), **log next/previous RR ratio** (4.23%), the
**0.5–5 Hz power fraction** (3.82%), and **next minus previous RR** (3.55%).
The top 15 also contains spectral centroid, 10–15 Hz power, spectral entropy,
previous RR and its ratio to local median, several amplitude/area measures, and
two local normalized-waveform samples near +3 to +6 ms after the annotated R
peak. Thus the forest relies on a mixture of rhythm context, slow
repolarization energy, amplitude shape statistics, and frequency content rather
than on raw waveform samples alone. This is consistent with the clinical
importance of beat timing and broad QRS/T morphology. Gini importance is
descriptive and biased toward variables with many candidate split points; it
is not a causal attribution.

<figure><img src="../results/figures/fig08_feature_importance.png" alt="Figure 8. Random-forest impurity importance for the top 15 input features. Colors identify feature families."><figcaption><b>Figure 8.</b> Top 15 inputs by normalized random-forest mean decrease in impurity. Scores quantify predictive usage in the fitted forest, not causal effect.</figcaption></figure>

## 6. Discussion

### 6.1 Principal findings

The experiment supports a nuanced answer to the research question. A classical,
interpretable single-lead pipeline **can** classify many ventricular-origin and
normal beats in unseen patients: V F1 reached 0.807 and N F1 0.961, with a
macro AUROC of 0.855. However, it **does not reliably detect supraventricular
ectopic beats**: recall was only 7.74%, F1 0.119, and AP 0.133. Consequently,
the apparent 92.85% accuracy is not evidence of a generally reliable arrhythmia
detector. The honest headline is a macro-F1 of 0.629 and a large gap between
the majority and minority classes.

This result reinforces the assignment's emphasis on class imbalance. Even with
per-beat F1, a single aggregate can hide which errors matter. Reporting both
per-class recall and macro-F1 exposes the failure of S detection that weighted
accuracy (0.918) and even accuracy itself conceal. In a screening application,
missing 92% of S beats would be unacceptable regardless of accuracy.

### 6.2 Why might S be so difficult?

Several mechanisms are consistent with the observed evidence. First, S beats
overlap N in morphology; Figure 4 shows near-identical median shapes and broad
envelopes. Their additional cue is timing (prematurity, compensatory pause),
but RR context from annotations can be noisy when adjacent beats themselves are
ectopic. Second, S prevalence is very low in development data (1.88%) and is
highly patient-specific. Third, the held-out distribution shifts: S comprises
3.75% of DS2, roughly twice its DS1 share, and record 232 alone contributes
1,382 of the 1,782 held-out S beats. The final forest predicts 1,356 of those
1,382 S beats as N; removing this one patient would raise pooled S recall from
7.74% to 34.0% (136 of 400). This concentration shows that the overall S
number is dominated by a severe patient-level domain shift rather than by
uniform weakness. A model selected by average validation
macro-F1 may still choose feature thresholds that favor N when morphology and
rhythm signals are ambiguous. Fourth, random forest is unweighted; although it
had the highest validation macro-F1, its recall on rare beats can remain low.
Cost-sensitive boosting raised balanced accuracy only marginally and did not
prove consistently superior in cross-validation, so simply upweighting classes
is not a guaranteed fix.

The V class benefits from much stronger morphological separation and greater
support, explaining F1 0.807. Its remaining errors are mostly V predicted as N
(565 beats), consistent with less extreme ventricular ectopy or ambiguous
fusion. The low S average precision (0.133 against a 3.75% prevalence) further
indicates that the weakness is not confined to a single hard decision cutoff:
the probability ranking for S is itself limited.

### 6.3 The value and limits of QRS benchmarking

The independent detector achieved 99.31% sensitivity and 99.39% PPV, showing
that the classical Pan–Tompkins stages remain effective on this relatively
clean, annotated benchmark. The outlier record 228 (90.16% sensitivity) shows
that amplitude variation can still challenge fixed exponential threshold
adaptation. Because classification uses reference R locations, these 695
missed detections do not affect the beat-classification scores reported above.
In a deployable system they would add a second error source, so detection and
classification should be evaluated jointly on prospective raw data.

### 6.4 Relation to prior work

Our feature families echo the morphology-plus-rhythm rationale of de Chazal et
al. [4], and the three-class target follows the AAMI2 variant of Llamedo and
Martínez [8]. The detector follows the classic Pan–Tompkins design [3], and
the classifiers are standard implementations [6,7,10]. Reported accuracies for
ECG arrhythmia classifiers depend strongly on data split, whether a patient is
shared across train/test, label grouping, and whether detected or annotated
R peaks are used. We therefore do not claim state-of-the-art superiority or
directly compare our single-lead, subject-disjoint macro-F1 with numbers from
different protocols. The contribution is a transparent benchmark and a
critical account of minority-class generalization.

### 6.5 Strengths

- **End-to-end signal-processing ownership.** Filtering, QRS detection,
  segmentation, feature extraction, training, evaluation, figures and documents
  are implemented and reproducible.
- **Strict patient separation.** Correcting the 201/202 subject overlap removes
  a subtle leakage path that is easy to miss when copying a standard record
  list.
- **Selection without test leakage.** DS2 is unlocked only after a candidate
  and its hyperparameters are fixed using DS1-only grouped CV.
- **Clinically meaningful error reporting.** Per-class recall, AP and
  patient-cluster CIs reveal the rare-class failure that accuracy hides.
- **Auditability.** Seeds, versions, hardware, hashes, per-beat probabilities,
  per-record metrics and code are preserved.

### 6.6 Limitations

1. **Single lead.** Only MLII is analyzed. Some arrhythmias are more evident in
   another lead, and the dataset's second lead is intentionally ignored.
2. **Reference-centered segmentation.** Classification uses expert R-peak
   annotations rather than detector outputs; deployment performance would be
   lower when automatic detection errors propagate.
3. **Limited external validity.** All data come from one historical,
   arrhythmia-enriched database. The 25 records deliberately selected for
   uncommon arrhythmias mean pooled statistics do not estimate prevalence in a
   general population [2]. No independent hospital cohort was tested.
4. **Small number of patients.** Twenty-three development records yield only
   three CV folds; macro-F1 SD is large (0.148). The confidence intervals on
   DS2 are wide. More patients and repeated grouped CV would stabilize model
   selection.
5. **Rare-class underperformance.** S recall is unacceptable for clinical use.
   Random forest is unweighted and our cost-sensitive alternatives did not
   clearly beat it in CV. More targeted approaches are needed.
6. **Label simplification.** Merging F into V follows AAMI2 but discards the
   distinction between pure ventricular ectopy and fusion; strict five-class
   performance is not claimed. Q beats were excluded.
7. **Restricted model space.** Only four classical candidates and limited
   hyperparameter grids were evaluated. Deep representation learning,
   hierarchical classification, cost-sensitive decision thresholds and
   calibration were not explored; no claim of optimality is made.
8. **Descriptive importance.** Mean decrease in impurity is not causal and can
   favor high-cardinality inputs. It is not a substitute for external
   explanation or clinical validation.

### 6.7 Implications and future work

The findings suggest three priorities. First, improve S recognition with
patient-adaptive but leakage-safe strategies, hierarchical models separating
"abnormal vs normal" from "S vs V", or targeted oversampling/augmentation
validated strictly by patient. Second, validate on an external multi-center
cohort and with more than one lead. Third, report calibration and operate at
clinically chosen sensitivity thresholds rather than default argmax decisions.
Any future model should be compared on this same frozen subject-disjoint split
with an explicit statement of how test data were used.

### 6.8 Clinical and ethical statement

This work is an academic signal-processing project on retrospective public
data. It is not a medical device, has not been prospectively validated, and
must not be used for diagnosis or treatment decisions. A false negative can
delay care; a false positive can cause unnecessary follow-up. Deployment would
require clinician involvement, regulatory review, bias/fairness assessment,
privacy protection and continuous monitoring.

## 7. Conclusion

An interpretable single-lead ECG pipeline was implemented end to end and
evaluated under a strict subject-disjoint MIT-BIH protocol. The random forest
selected solely by DS1 grouped cross-validation achieved 92.85% accuracy but
only 0.629 macro-F1 and 62.91% balanced accuracy on held-out patients. It
detected normal and ventricular-origin beats reasonably well (F1 0.961 and
0.807) but missed most supraventricular ectopic beats (F1 0.119). The QRS
detector performed strongly (99.31% sensitivity, 99.39% PPV). The project's
central lesson is that rigorous signal-processing evaluation must align the
metric with the clinical question, respect patient boundaries, and report
where a model fails. Reproducible code and artifacts make every number in this
report traceable and provide a foundation for improving rare-class detection.

## Data and Code Availability

The public GitHub repository containing code, README, environment specification,
tests, outputs and PDFs is:

**https://github.com/ChaosCyan/bmsp-ecg-arrhythmia**

The raw data are available from PhysioNet at
<https://physionet.org/content/mitdb/1.0.0/> (DOI 10.13026/C2F305) under the
Open Data Commons Attribution License v1.0. Raw WFDB files are not
redistributed in the repository; `python -m bmsp_ecg download` retrieves and
checksum-verifies them. Reproducibility is anchored by random seed 2026,
patient-grouped CV, one final test evaluation, and per-record data hashes.

<div class="page-break"></div>

## References

<ol class="refs">
<li>Moody, G. B., &amp; Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. <i>IEEE Engineering in Medicine and Biology Magazine, 20</i>(3), 45–50. https://doi.org/10.1109/51.932724</li>
<li>Moody, G., &amp; Mark, R. (2005). <i>MIT-BIH Arrhythmia Database</i> (version 1.0.0) [Data set]. PhysioNet. https://doi.org/10.13026/C2F305</li>
<li>Pan, J., &amp; Tompkins, W. J. (1985). A real-time QRS detection algorithm. <i>IEEE Transactions on Biomedical Engineering, BME-32</i>(3), 230–236. https://doi.org/10.1109/TBME.1985.325532</li>
<li>de Chazal, P., O'Dwyer, M., &amp; Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. <i>IEEE Transactions on Biomedical Engineering, 51</i>(7), 1196–1206. https://doi.org/10.1109/TBME.2004.827359</li>
<li>Association for the Advancement of Medical Instrumentation. (1998). <i>Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms</i> (ANSI/AAMI EC57:1998/(R)2008). AAMI.</li>
<li>Breiman, L. (2001). Random forests. <i>Machine Learning, 45</i>(1), 5–32. https://doi.org/10.1023/A:1010933404324</li>
<li>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In <i>Advances in Neural Information Processing Systems 30</i> (pp. 3146–3154).</li>
<li>Llamedo, M., &amp; Martínez, J. P. (2011). Heartbeat classification using feature selection driven by database generalization criteria. <i>IEEE Transactions on Biomedical Engineering, 58</i>(3), 616–625. https://doi.org/10.1109/TBME.2010.2068048</li>
<li>Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., &amp; Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. <i>Circulation, 101</i>(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215</li>
<li>Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research, 12</i>, 2825–2830.</li>
</ol>

<div class="page-break"></div>

## Appendix A. Held-Out Results by Record

Performance varies markedly across the 21 held-out patients. The table below
reports number of usable beats, accuracy, and macro-F1 computed over classes
that are actually present for that record. `macro_f1` within a single record
can therefore use fewer than three classes and should not be compared directly
with the pooled three-class macro-F1. Full per-record counts are in
`results/tables/test_per_record_metrics.csv`.

| Record | Beats | Accuracy | Macro-F1 (present classes) | N | S | V |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 2,271 | 1.000 | 1.000 | 2,237 | 33 | 1 |
| 103 | 2,083 | 1.000 | 0.833 | 2,081 | 2 | 0 |
| 105 | 2,567 | 0.973 | 0.711 | 2,526 | 0 | 41 |
| 111 | 2,124 | 0.987 | 0.530 | 2,123 | 0 | 1 |
| 113 | 1,794 | 0.999 | 0.900 | 1,788 | 6 | 0 |
| 117 | 1,534 | 0.975 | 0.494 | 1,533 | 1 | 0 |
| 121 | 1,862 | 0.999 | 0.555 | 1,860 | 1 | 1 |
| 123 | 1,517 | 0.994 | 0.999 | 1,514 | 0 | 3 |
| 200 | 2,600 | 0.970 | 0.683 | 1,742 | 30 | 828 |
| 210 | 2,648 | 0.974 | 0.620 | 2,421 | 22 | 205 |
| 212 | 2,747 | 1.000 | 1.000 | 2,747 | 0 | 0 |
| 213 | 3,250 | 0.895 | 0.520 | 2,640 | 28 | 582 |
| 214 | 2,258 | 0.767 | 0.641 | 2,001 | 0 | 257 |
| 219 | 2,154 | 0.838 | 0.602 | 2,082 | 7 | 65 |
| 221 | 2,427 | 1.000 | 0.999 | 2,031 | 0 | 396 |
| 222 | 2,481 | 0.938 | 0.755 | 2,272 | 209 | 0 |
| 228 | 2,053 | 0.998 | 0.832 | 1,688 | 3 | 362 |
| 231 | 1,570 | 0.996 | 0.555 | 1,567 | 1 | 2 |
| 232 | 1,780 | 0.224 | 0.186 | 398 | 1,382 | 0 |
| 233 | 3,077 | 0.904 | 0.673 | 2,229 | 7 | 841 |
| 234 | 2,753 | 0.982 | 0.664 | 2,700 | 50 | 3 |

Several records with zero or only a handful of S beats have very high accuracy
but cannot inform S generalization. Conversely, records with substantial S
burden dominate the pooled recall. This clustering is precisely why a
record-cluster bootstrap was used and why per-class results should be read
alongside the pooled score.
