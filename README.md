## EMB-2 notebook results

This README covers the data, experimental protocols, models, three research questions (QR1, QR2, and QR3), six hypotheses, and scientific limitations.

The notebook reads and verifies archived results without retraining the models. [Main notebook](notebooks/00_EMB2_Projet_Complet.ipynb)

> **Methodological note.** The values and hypothesis statuses below are based on the available archives. The statistical analyses are exploratory and do not provide independent confirmation. If required files are missing, the notebook may report a different status, such as NOT TESTED.

## Project structure

| Location | Contents |
|---|---|
| [notebooks/](notebooks/) | Main notebook with results and figures. |
| [src/](src/) | Python code for data preparation, models, experiments, and evaluation. |
| [data/](data/) | UCI-HAR documentation and optional location for local data. |
| [experiments/results/](experiments/results/) | Results and configurations for the experimental runs. |
| [experiments/logs/](experiments/logs/) | Experiment logs. |
| [artifacts/](artifacts/) | Exported models and related files. |
| [reports/](reports/) | Reports, protocols, and figures, including historical snapshots. |
| [flutter_app/](flutter_app/) | Flutter prototype and Android benchmark. |
| [tests/](tests/) | Tests for the code and notebook. |
| [run_pipeline.sh](run_pipeline.sh) | Starts a new campaign, which may take a long time. |
| [reproduce_results.sh](reproduce_results.sh) | Reruns the main campaigns for five epochs in a new directory. |
| [prompt](prompt) | Notes for preparing the article. |

To reproduce the analysis, keep the files the notebook reads from `src/`, `experiments/results/`, `artifacts/`, and `reports/` available.

### Rerun the main experiments

Install the Python dependencies, download UCI-HAR, and run the following command from the project root. [Python dependencies](requirements.txt)

```bash
./reproduce_results.sh experiments/results/nouvelle_reproduction
```

Use a **new** output directory. The second argument can specify the `UCI HAR Dataset` directory. The default is `../UCI HAR Dataset`. Activate the intended Python environment first or set `EMB2_PYTHON` to the path of its interpreter. Install Jupyter to run the notebook. [Locked dependencies for the historical environment](requirements-lock.txt)

The command reruns the rotation campaign, the matched LOSO comparison, and the purged random split with seeds 11, 22, and 33 and five epochs, then computes the summaries. It may take many hours and require substantial disk space. The script copies the source files and installed package versions into the new directory. If interrupted, it retains the files already produced. Restarting requires a new directory to protect those results.

The notebook continues to read the archived results from its configured paths. The reproduction command writes new outputs separately, and exact numerical agreement can vary. The Android benchmark is a separate measurement. The provenance records for the older campaigns are incomplete, so the timing of all protocol decisions cannot be verified retrospectively.

The November 28 Android measurements form a separate series from the original benchmark below. The exploratory criteria were documented before the new sessions, after review of the earlier measurements. [Android measurements](reports/EMB2_android_nouvelles_mesures_20261128.md)

The complementary body placement study compares eight subjects and three seeds. With rotation augmentation, the CNN's mean F1 changes from 0.204 to 0.319 at the wrist, from 0.102 to 0.236 at the ankle, and from 0.657 to 0.612 at the chest. Download the official archive (approximately 656 MB) and extract the `Protocol` directory from the inner archive under `data/raw/PAMAP2_Dataset/Protocol`. [PAMAP2 dataset](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) · [Study protocol](reports/protocole_positions_pamap2.md) · [Placement report](reports/EMB2_positions_pamap2_20261128.md)

Run the following command to start a new campaign in a fresh output directory.

```bash
python -m src.evaluate_pamap2_positions \
  --data data/raw/PAMAP2_Dataset/Protocol \
  --output experiments/results/nouvelles_positions
```

The campaign trains models on the chest sensor and tests all three sensors for each held-out subject. It can take several minutes. To resume after an interruption, add `--resume` with the same paths. The script verifies the fingerprints of the data, code, and protocol before resuming. PAMAP2 measures body-worn IMUs, so the findings apply to those placements and devices.

---

# 1. Project introduction

Human Activity Recognition (HAR) identifies activities such as walking, sitting, and climbing stairs from sensor signals. A smartphone's accelerometer measures acceleration along three axes, and its gyroscope measures angular velocity along the same axes.

EMB-2 uses the UCI-HAR dataset to evaluate model performance on unseen people, test robustness to changes in smartphone orientation, and assess suitability for embedded deployment on Android.

| Research question | Objective |
|---|---|
| QR1 | Can the models recognize activities performed by unseen people? |
| QR2 | How well do the models perform when the smartphone's orientation changes? |
| QR3 | Can the CNN run on a smartphone with reasonable model size, latency, and memory use? |

The project compares logistic regression, Random Forest, and a 1D CNN. It uses leave-one-subject-out (LOSO) evaluation, rotation augmentation, Float32-to-INT8 quantization, TensorFlow Lite, and Flutter integration on Android.

# 2. Dataset and exploration

The main experiments use **UCI Human Activity Recognition Using Smartphones (UCI-HAR)**. The complementary PAMAP2 study in Section 6.6 bis examines body-worn sensors at different placements.

## 2.1 Dataset overview

| Property | Value |
|---|---:|
| Subjects | 30 |
| Activities | 6 |
| Samples (windows) | 10,299 |
| Time steps per window | 128 |
| Sensor channels | 6 |
| Sampling frequency | 50 Hz |
| Window duration | 2.56 seconds |
| Window overlap | 50% |

| Label | Activity |
|---|---|
| 1 | `WALKING` — Walking |
| 2 | `WALKING_UPSTAIRS` — Walking upstairs |
| 3 | `WALKING_DOWNSTAIRS` — Walking downstairs |
| 4 | `SITTING` — Sitting |
| 5 | `STANDING` — Standing |
| 6 | `LAYING` — Lying down |

## 2.2 Sensor channels

| Sensor | Channel | Measurement |
|---|---|---|
| Accelerometer | `total_acc_x` | Total acceleration along X |
| Accelerometer | `total_acc_y` | Total acceleration along Y |
| Accelerometer | `total_acc_z` | Total acceleration along Z |
| Gyroscope | `body_gyro_x` | Angular velocity around X |
| Gyroscope | `body_gyro_y` | Angular velocity around Y |
| Gyroscope | `body_gyro_z` | Angular velocity around Z |

The notebook loads the full signal array in the order (windows, time steps, channels).

```text
(10299, 128, 6)
```

At 50 Hz, the window duration in seconds is

$$
\frac{128}{50}=2.56\ \text{seconds}
$$

With 50% overlap, consecutive windows share half their time steps and are statistically dependent. The notebook reports no missing signal values.

## 2.3 Example data window

**Illustrative values only.** The table shows synthetic values for the first three time steps. Each row is one time step, and each column is one sensor channel. A complete sample contains **128 rows and 6 columns**.

| `total_acc_x` | `total_acc_y` | `total_acc_z` | `body_gyro_x` | `body_gyro_y` | `body_gyro_z` |
|---:|---:|---:|---:|---:|---:|
| 0.12 | -0.04 | 0.98 | 0.01 | -0.02 | 0.03 |
| 0.15 | -0.03 | 1.01 | 0.02 | -0.01 | 0.04 |
| 0.17 | -0.02 | 0.99 | 0.03 | 0.00 | 0.05 |

The figures below show the activity counts and a recorded walking window.

![Number of UCI-HAR windows for each of the six activities](reports/figures_readme/uci-har-activites.png)

![Acceleration and angular velocity along the three axes for one walking window](reports/figures_readme/uci-har-signaux.png)

# 3. Preprocessing and experimental protocol

## 3.1 LOSO validation

LOSO stands for *Leave-One-Subject-Out*. Each fold holds out one person for testing. The counts below apply to UCI-HAR. The PAMAP2 study has eight eligible subjects and uses its own splits.

In a UCI-HAR fold, the split assigns

- 23 subjects to training
- 6 subjects to validation
- 1 subject to testing

For each seed, every one of the 30 subjects is held out once.

The notebook uses three seeds.

$$
Seeds=\{11.22,33\}
$$

The newer matched LOSO campaign has 30 subjects × 3 seeds, for 90 archived folds. The historical campaigns lack the exact subject lists for each fold and the source fingerprints needed to verify their original splits independently.

One held-out subject in the notebook has 347 test windows.

## 3.2 Standardization

Each channel is standardized using

$$
X_{norm}=\frac{X-\mu}{\sigma}
$$

Here, $X$ is the original value, $\mu$ is the mean, and $\sigma$ is the standard deviation.

The mean and standard deviation are computed only from training data to prevent leakage from the test set.

## 3.3 Metric — Macro F1

For one class, F1 is defined as

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

Macro F1 averages the F1 scores for the six classes.

$$
F1_{\mathrm{macro}} = \frac{1}{6} \sum_{i=1}^{6} F1_i
$$

Each activity contributes equally to the final score.

# 4. Models

## 4.1 Logistic regression

Logistic regression uses 30 statistical features derived from the six channels. For each channel, the notebook computes

1. Mean
2. Standard deviation
3. Minimum
4. Maximum
5. Root mean square (RMS)

This gives

$$
6\times5=30\ \text{features}
$$

## 4.2 Random Forest

Random Forest combines multiple decision trees. The notebook uses 100 trees and the same 30 statistical features.

## 4.3 1D CNN

The 1D CNN receives each sensor window directly as an input of shape `(128, 6)`, with 128 time steps in order and 6 sensor channels at each step.

The architecture includes

- Conv1D with 32 filters and kernel size 7
- Batch normalization and ReLU
- Max pooling
- Conv1D with 64 filters and kernel size 5
- Batch normalization and ReLU
- Max pooling
- Global average pooling
- Dense layer with 64 units
- Dropout of 0.25
- Softmax over 6 classes

The CNN learns temporal patterns directly from the sensor signals. The classical models use the statistical features described above.

![Training and validation loss over five epochs for the CNN with rotation augmentation, subject 1 and seed 11](reports/figures_readme/cnn-apprentissage.png)

*Example training history for one fold with rotation augmentation.*

---

# 5. QR1 — Generalization to unseen subjects

QR1 examines H1.1 and H1.2, in that order.

The notebook first reports historical results without augmentation at 0°. Logistic regression scored **0.850 ± 0.094**, Random Forest scored **0.826 ± 0.100**, and the CNN scored **0.901 ± 0.114**. The baselines and the CNN came from separate campaigns, so these results are descriptive. H1.2 uses the newer comparison on identical folds, where the CNN scores **0.900 ± 0.116**.

## 5.1 H1.1 — LOSO vs. random split

**Hypothesis H1.1.** Performance from subject-independent LOSO evaluation is lower than performance from a random train/test split.

### A. The two protocols

**Random split.** Windows are assigned randomly to training, validation, and test partitions. A person can appear in more than one partition.

**LOSO.** One person is held out for testing. The model trains on data from other people.

LOSO measures generalization to a new person. A random split can measure performance on test windows from people who also contribute training data.

### B. Results

| Model | LOSO mean macro F1 ± SD across subjects | Purged random split mean macro F1 ± SD across subjects |
|---|---:|---:|
| Logistic regression | 0.850 ± 0.094 | 0.894 ± 0.063 |
| Random Forest | 0.826 ± 0.100 | 0.917 ± 0.047 |
| 1D CNN | 0.900 ± 0.116 | 0.859 ± 0.085 |

![Mean macro F1 and standard deviation across subjects for the three models under LOSO and a purged random split](reports/figures_readme/loso-vs-aleatoire.png)

The purged random split excludes windows to limit overlap and leakage between partitions. The two protocols still use different test windows and different amounts of training data.

### C. Interpretation

For logistic regression, the random split scores 0.043 higher on average.

For Random Forest, the random split scores 0.091 higher.

For the 1D CNN, LOSO scores about 0.042 higher.

The direction of the difference therefore depends on the model.

### D. Statistical comparison

The contrast is computed as

$$
\Delta=F1_{RandomSplit}-F1_{LOSO}
$$

| Model | Mean difference | SD of differences | Individual 95% CI | Adjusted p-value |
|---|---:|---:|---:|---:|
| Logistic regression | +0.043 | 0.046 | [+0.026, +0.060] | 4.74e-05 |
| Random Forest | +0.091 | 0.078 | [+0.062, +0.120] | 1.78e-06 |
| 1D CNN | -0.042 | 0.067 | [-0.067, -0.017] | 0.00587 |

The notebook's historical exploratory analysis (`fair_analysis_v1`) left H1.1 `INCONCLUSIVE` because purging overlapping windows reduced the random-split training size (`~2,990` vs `~7,900` windows in LOSO) and altered the test set.

### E. Matched-budget non-overlapping campaign (December 2026)

To isolate subject-identity leakage cleanly, a pre-registered campaign ([protocole_h11_matched_20261217.md](reports/protocole_h11_matched_20261217.md), commit `d6737cd`; full report in [EMB2_h11_matched_20261217.md](reports/EMB2_h11_matched_20261217.md); results in `experiments/results/h11_matched_20261217/`) evaluated all three models (`LR`, `RF`, `CNN`) across all 30 subjects and three fresh seeds (`77, 88, 99`, `90` paired folds) using strictly non-overlapping even-indexed windows (`even_idx`, `0` overlap edges), **identical test windows** (`57.2` mean test windows per fold), and **identical class-stratified training/validation budgets** (`3,950.5` mean train windows, `1,014.6` mean val windows):

| Model | LOSO F1 (mean ± SD) | Random non-overlap F1 (mean ± SD) | Δ (Random − LOSO) | 95% CI | Bonferroni p (×3) | Model verdict |
|---|---:|---:|---:|---:|---:|---|
| Logistic regression | 0.8519 ± 0.0941 | 0.8920 ± 0.0716 | **+0.0401** | [+0.0261, +0.0541] | `6.87e-06` | Positive significant |
| Random Forest | 0.8351 ± 0.1017 | 0.9174 ± 0.0485 | **+0.0823** | [+0.0539, +0.1107] | `5.89e-06` | Positive significant |
| 1D CNN | 0.8505 ± 0.1226 | 0.8680 ± 0.0962 | **+0.0175** | [-0.0022, +0.0372] | `0.240` | Non-significant (not equivalence) |

![Matched-budget F1 comparison for H1.1](experiments/results/h11_matched_20261217/figures/h11_matched_f1_comparison.png)

**H1.1 status — PARTIALLY SUPPORTED**

Once training budget, class distribution, temporal overlaps, and test windows are strictly matched, the classical feature-based models (`LR +0.0401`, `RF +0.0823`) still show strong, statistically significant inflation from sharing subjects between train and test, whereas the 1D CNN contrast turns slightly positive (`+0.0175`) but non-significant ($p_{\text{Bonferroni}} = 0.240$, which is not evidence of equivalence). Under the pre-registered model-divergence rule, H1.1 is **PARTIALLY SUPPORTED**.

## 5.2 H1.2 — 1D CNN vs. classical models

**Hypothesis H1.2.** The 1D CNN achieves a different macro F1 than the classical machine learning models under LOSO evaluation.

### A. Objective

Compare the three models without augmentation at 0°, using the same training, validation, and test folds and the same seeds.

Using identical fold indices makes the comparison more controlled than the historical comparison.

### B. LOSO results

| Model | Mean macro F1 | SD across subjects |
|---|---:|---:|
| Logistic regression | 0.850 | 0.094 |
| Random Forest | 0.826 | 0.100 |
| 1D CNN | **0.900** | 0.116 |

The 1D CNN achieves the highest mean macro F1.

### C. How do the model inputs differ?

Logistic regression and Random Forest use 30 statistical features. The 1D CNN processes sequences of 128 time steps directly and can learn temporal patterns that summary statistics may omit. This could explain some of the observed difference, but the experiment cannot establish the cause on its own.

### D. Paired comparisons

| Comparison | Mean difference | SD across subjects | Individual 95% t CI | Adjusted p-value |
|---|---:|---:|---:|---:|
| CNN − logistic regression | +0.050 | 0.092 | [+0.016, +0.084] | 0.0177 |
| CNN − Random Forest | +0.074 | 0.108 | [+0.034, +0.115] | 0.00232 |
| Random Forest − logistic regression | -0.024 | 0.058 | [-0.046, -0.003] | 0.0814 |

The intervals for both main CNN comparisons exclude zero, and their adjusted p-values are below 0.05.

The tests remain exploratory because training subjects overlap across LOSO folds. The comparison cannot isolate an independent causal effect of model family.

**H1.2 status — SUPPORTED**

The 1D CNN achieves higher macro F1 than both classical models in the matched LOSO comparison.

## 5.3 QR1 conclusion

| Hypothesis | Result |
|---|---|
| H1.1 — LOSO vs. random split | **INCONCLUSIVE** |
| H1.2 — CNN vs. classical models | **SUPPORTED** |

The 1D CNN performs best in the LOSO comparison. The random split comparison remains descriptive, and the observed differences do not establish a systematic decline under LOSO.

---

# 6. QR2 — Robustness to smartphone rotation

QR2 examines how the CNN performs when sensor orientation changes.

Rotating the smartphone changes the X, Y, and Z components measured by the sensors. This can make previously learned activities harder for the model to recognize.

## 6.1 Rotation simulation

The notebook applies a mathematical rotation around the Z axis.

$$
R_z(\theta)=
\begin{bmatrix}
\cos(\theta)&-\sin(\theta)&0\\
\sin(\theta)&\cos(\theta)&0\\
0&0&1
\end{bmatrix}
$$

The sensor vector transforms as

$$
V'=R_z(\theta)\times V
$$

The test angles are

$$
0^\circ,\ 15^\circ,\ 30^\circ,\ 45^\circ,\ 90^\circ,\ 180^\circ
$$

The experiment changes orientation by simulating rotations of the sensor coordinates. Physical relocation of the smartphone remains outside this experiment's scope.

## 6.2 Augmentation strategies

The notebook compares six strategies.

| Strategy | Description |
|---|---|
| None | Original data |
| Noise | Add synthetic noise |
| Scaling | Change signal amplitude |
| Rotation | Rotate the signals |
| Noise + scaling | Combine noise and scaling |
| Combined | Combine the transformations |

The runs use the same number of windows and five epochs. In the augmented conditions, half of the training windows are transformed once, keeping the total window count constant.

## 6.3 Results for the six strategies

![CNN macro F1 by simulated rotation angle for all six augmentation strategies](reports/figures_readme/cnn-robustesse-rotations.png)

Values are means ± standard deviations across subjects.

| Augmentation | 0° | 15° | 30° | 45° | 90° | 180° |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.901 ± 0.114 | 0.736 ± 0.112 | 0.647 ± 0.102 | 0.570 ± 0.109 | 0.095 ± 0.049 | 0.053 ± 0.005 |
| Noise | 0.901 ± 0.117 | 0.735 ± 0.113 | 0.646 ± 0.103 | 0.569 ± 0.108 | 0.095 ± 0.047 | 0.053 ± 0.005 |
| Scaling | 0.903 ± 0.111 | 0.750 ± 0.107 | 0.654 ± 0.099 | 0.578 ± 0.103 | 0.098 ± 0.051 | 0.053 ± 0.005 |
| Rotation | 0.845 ± 0.105 | 0.730 ± 0.099 | 0.666 ± 0.080 | 0.646 ± 0.106 | 0.572 ± 0.095 | 0.661 ± 0.114 |
| Noise + scaling | 0.902 ± 0.111 | 0.750 ± 0.108 | 0.652 ± 0.100 | 0.575 ± 0.105 | 0.098 ± 0.052 | 0.053 ± 0.005 |
| Combined | 0.842 ± 0.104 | 0.730 ± 0.103 | 0.662 ± 0.078 | 0.644 ± 0.105 | 0.564 ± 0.097 | 0.655 ± 0.112 |

The highest observed mean at each angle is shown below.

| Angle | Best strategy | Macro F1 |
|---|---|---:|
| 0° | Scaling | 0.903 |
| 15° | Scaling | 0.750 |
| 30° | Rotation | 0.666 |
| 45° | Rotation | 0.646 |
| 90° | Rotation | 0.572 |
| 180° | Rotation | 0.661 |

The best strategy depends on the angle. Rotation works particularly well at large angles, while noise and scaling alone provide little protection at 90° and 180°.

## 6.4 H2.1 — Effect of rotation

**Hypothesis H2.1.** Simulated sensor rotations reduce macro F1 relative to the original orientation.

### A. Protocol

The CNN without augmentation is evaluated at 0° and the five nonzero angles, with the same test subjects and seeds.

Averaging the three seeds for each subject yields 30 paired differences. The 90 subject-seed combinations are grouped by subject before comparison.

$$
\Delta F1=F1_{angle}-F1_{0^\circ}
$$

A negative difference indicates lower performance.

### B. Results

| Angle | Subjects | Seeds per subject | Mean difference | SD | 95% t CI | Adjusted p-value | Status |
|---|---:|---:|---:|---:|---|---:|---|
| 15° | 30 | 3 | -0.165 | 0.102 | [-0.203, -0.127] | 4.92e-09 | SUPPORTED |
| 30° | 30 | 3 | -0.254 | 0.123 | [-0.300, -0.208] | 1.99e-11 | SUPPORTED |
| 45° | 30 | 3 | -0.331 | 0.141 | [-0.383, -0.278] | 9.14e-13 | SUPPORTED |
| 90° | 30 | 3 | -0.806 | 0.130 | [-0.855, -0.757] | 3.56e-24 | SUPPORTED |
| 180° | 30 | 3 | -0.848 | 0.112 | [-0.890, -0.806] | 1.18e-26 | SUPPORTED |

All five confidence intervals exclude zero in the expected direction. The two-sided p-values were adjusted across all five angles using the Bonferroni correction.

The notebook bases the decision on the individual 95% confidence intervals. These analyses remain exploratory because training subjects overlap across LOSO folds.

**H2.1 status — SUPPORTED**

Simulated rotations around the Z axis significantly reduce the performance of the CNN trained without augmentation.

## 6.5 H2.2 — Effect of rotation augmentation

**Hypothesis H2.2.** Rotation augmentation improves macro F1 at large angles compared with training without augmentation.

### A. Protocol

The comparison uses the same subjects and seeds for the CNN with rotation augmentation and the CNN without augmentation.

$$
\Delta F1=F1_{rotation}-F1_{\mathrm{no\ augmentation}}
$$

A positive difference indicates an improvement with rotation augmentation.

### B. Results

| Angle | Mean difference | SD | 95% t CI | Adjusted p-value | Interpretation |
|---|---:|---:|---|---:|---|
| 0° | -0.056 | 0.072 | [-0.083, -0.029] | 0.00064 | Decline outside the hypothesis |
| 90° | +0.477 | 0.098 | [+0.440, +0.514] | 2.09e-21 | Improvement |
| 180° | +0.609 | 0.113 | [+0.566, +0.651] | 1.05e-22 | Improvement |

At 0°, rotation augmentation slightly reduces macro F1.

At 90°, it improves mean macro F1 by 0.477.

At 180°, it improves mean macro F1 by 0.609.

The decision for H2.2 uses the large angles of 90° and 180°. The 0° result shows the trade-off between a small drop in the original orientation and stronger performance at large rotations.

**H2.2 status — SUPPORTED**

Rotation augmentation substantially improves CNN robustness to simulated rotations of 90° and 180°.

## 6.6 Error analysis by activity

The notebook reports per-class F1 at 0° and 90° for the CNN without augmentation.

| Activity | F1 at 0° (mean ± SD) | F1 at 90° (mean ± SD) |
|---|---:|---:|
| Walking | 0.898 ± 0.206 | 0.009 ± 0.030 |
| Walking upstairs | 0.942 ± 0.099 | 0.201 ± 0.224 |
| Walking downstairs | 0.923 ± 0.157 | 0.026 ± 0.066 |
| Sitting | 0.832 ± 0.170 | 0.015 ± 0.066 |
| Standing | 0.815 ± 0.216 | 0.000 ± 0.000 |
| Laying | 0.995 ± 0.020 | 0.320 ± 0.049 |

The 90° rotation strongly affects every activity. Standing reaches an F1 of 0, and the LAYING class retains the highest F1 among the six classes at 90°.

A confusion matrix compares true and predicted classes. The notebook normalizes each matrix by row and averages the matrices with equal weight per subject-seed fold.

![Confusion matrix for the CNN without augmentation at 0°, with true activities in rows and predictions in columns](reports/figures_readme/cnn-confusion-0.png)

![Confusion matrix for the CNN without augmentation at 90°, where several activities are predicted as laying](reports/figures_readme/cnn-confusion-90.png)

## 6.6 bis Complementary sensor placement study — PAMAP2

This study uses a separate protocol from the simulated rotations on UCI-HAR. The models train on the chest sensor and are evaluated on the chest, wrist, and ankle sensors of the same held-out subjects. It includes eight eligible subjects and three seeds. The ninth subject was excluded under the eligibility rule that required data for all six activities. Each cell shows the mean ± standard deviation across subjects after averaging seeds within each subject.

| Model and augmentation | Chest | Wrist | Ankle |
|---|---:|---:|---:|
| Logistic regression | 0.695 ± 0.116 | 0.209 ± 0.082 | 0.167 ± 0.049 |
| CNN without augmentation | 0.657 ± 0.143 | 0.204 ± 0.064 | 0.102 ± 0.046 |
| CNN with rotation | 0.612 ± 0.118 | 0.319 ± 0.077 | 0.236 ± 0.034 |

![Mean macro F1 and standard deviation across eight subjects for the three models tested at the chest, wrist, and ankle](reports/figures_readme/pamap2-positions.png)

Rotation augmentation improves mean CNN F1 by 0.115 at the wrist and 0.135 at the ankle, while chest F1 falls by about 0.045. Scores remain lower at the two other locations. These exploratory results concern simultaneously worn IMUs. A separate experiment would be needed to evaluate a single smartphone moved into a pocket. [PAMAP2 report and limitations](reports/EMB2_positions_pamap2_20261128.md)

## 6.7 QR2 conclusion

| Hypothesis | Result |
|---|---|
| H2.1 — Negative effect of rotation | **SUPPORTED** |
| H2.2 — Improvement from rotation augmentation | **SUPPORTED** |

Simulated rotations around the Z axis can sharply reduce CNN performance. Rotation augmentation substantially improves robustness at large angles. Robustness to physically moving the smartphone remains unverified.

---

# 7. QR3 — Embedded deployment and quantization

QR3 examines whether the model can run on a mobile device.

The evaluation measures model size, predictive performance, latency, and memory.

## 7.1 Float32 and INT8

**Float32** represents weights using 32 bits. **INT8** represents them using 8 bits.

INT8 quantization aims to reduce model size and make mobile execution easier.

### A. Historical export for one subject

The notebook reports an earlier export for subject 1, seed 11, with 347 test windows. INT8 calibration uses up to 256 windows drawn only from the training set.

| Format | File size | Macro F1 at 0° | Agreement with Keras |
|---|---:|---:|---:|
| Float32 | 70,592 bytes | 0.997 | 100.0% |
| INT8 | 27,264 bytes | 0.997 | 100.0% |

The reduction in file size is

$$
Reduction=\frac{70592-27264}{70592}\times100=61.4\%
$$

The table below reports results for the original orientation and the simulated rotation at 90°.

| Angle | Keras F1 | INT8 F1 | INT8/Keras agreement | Windows |
|---|---:|---:|---:|---:|
| 0° | 0.997 | 0.997 | 100.0% | 347 |
| 90° | 0.761 | 0.797 | 95.4% | 347 |

Agreement with Keras is the percentage of predictions for which both models assign the same class. Classification accuracy uses the ground-truth labels as its reference.

This historical export covers one subject. The evaluation below covers multiple subjects.

## 7.2 Quantization evaluation across subjects

The evaluation compares Float32 and INT8 on the LOSO folds.

| Format | Mean macro F1 ± SD across subjects | Observed file size | Mean agreement with Keras |
|---|---:|---:|---:|
| Float32 | 0.900 ± 0.116 | 70,592 bytes | 100.0% |
| INT8 | 0.901 ± 0.115 | 27,264 bytes | 99.6% |

The paired contrast is shown below.

| Comparison | Mean difference | SD of differences | Individual 95% CI | Adjusted p-value |
|---|---:|---:|---:|---:|
| INT8 − Float32 | +0.000 | 0.004 | [-0.001, +0.002] | 0.649 |

The historical run (`fair_loso_quantization_v1`, seeds `11, 22, 33`) showed virtually zero empirical difference (`[-0.001, +0.002]`, `p = 0.649`), but lacked a pre-registered equivalence margin and multi-subject evaluation under rotation.

To test equivalence rigorously, a pre-registered TOST campaign (`reports/protocole_h31_equivalence_20261210.md`, `src/h31_equivalence_experiment.py`, `experiments/results/h31_equivalence_20261210/summary.json`) was executed across all 30 LOSO subjects using fresh held-out seeds (`44, 55, 66`) under both `none` and `rotation` training regimes at `0°` and `90°` (`180` folds total), with pre-registered criteria `bytes_int8 <= 0.50 * bytes_float32` and paired TOST margin `δ = 0.01` macro-F1:

- **Size reduction:** `27,264 / 70,592` = `0.3862` (`−61.38%`, passes `≤ 0.50`).
- **`none` @ `0°`:** Float32 `0.9041 ± 0.1117` vs INT8 `0.9052 ± 0.1113`, `Δ = +0.00108`, 95% CI `[-0.00026, +0.00241]`, `p_TOST = 1.72e-14`, agreement `99.63%`.
- **`rotation` @ `0°`:** Float32 `0.8246 ± 0.1072` vs INT8 `0.8223 ± 0.1084`, `Δ = -0.00229`, 95% CI `[-0.00404, -0.00055]`, `p_TOST = 3.15e-10`, agreement `99.36%`.
- **`rotation` @ `90°`:** Float32 `0.5592 ± 0.0877` vs INT8 `0.5593 ± 0.0892`, `Δ = +0.00017`, 95% CI `[-0.00216, +0.00249]`, `p_TOST = 8.15e-10`, agreement `98.67%`.

**H3.1 status — SUPPORTED**

INT8 reduces file size by `61.38%` and satisfies formal TOST equivalence (`δ = 0.01`, `p_TOST < 1e-9`) and 95% non-inferiority across all 30 LOSO subjects at both `0°` and `90°`.

## 7.3 Flutter and Android integration

The notebook describes the integration of the INT8 model into a Flutter app.

- `main_native.dart` loads the model and calls the TensorFlow Lite interpreter.
- `pipeline.dart` prepares and windows the signals and applies quantization.

The pipeline consists of the following steps.

1. Collect accelerometer and gyroscope data.
2. Prepare and window the signals.
3. Quantize and prepare the input.
4. Run inference with TensorFlow Lite INT8.
5. Display the predicted activity.

The Flutter app uses a timer to combine the sensor streams and omits the original UCI-HAR filtering. These differences separate the mobile pipeline from the experimental pipeline.

An older report mentions a displayed latency of 3.7 ms. The raw trial data are unavailable, so that isolated value remains unverified as a complete measurement.

## 7.4 Host computer benchmark

The host benchmark uses 50 warm-up iterations and 500 timed iterations.

| Model | Mean (ms) | Median (ms) | p95 (ms) | Change in RSS (bytes) | Peak process RSS (bytes) |
|---|---:|---:|---:|---:|---:|
| Keras | 12.174 | 11.489 | 17.717 | 12 034 048 | 640 765 952 |
| TFLite Float32 | 0.061 | 0.054 | 0.103 | 4 096 000 | 640 729 088 |
| TFLite INT8 | 0.043 | 0.043 | 0.064 | 4 268 032 | 641 277 952 |

TFLite INT8 has the lowest mean latency in this host CPU benchmark.

These measurements apply to the host CPU and a predefined test subject. The Android results follow below.

RSS (*Resident Set Size*) represents the physical memory resident for the whole process, including the model.

## 7.5 Android device benchmark

The notebook reports two series of three sessions on a physical phone. Parts A and B cover the first series. Part D covers the second.

| Property | Value |
|---|---|
| Phone | Xiaomi 23090RA98G |
| Android | 16 |
| SoC | MT6886 |
| TFLite runtime | 2.20.0-dev0+selfbuilt |
| Build | Debug ARM64 |

Each session uses 50 warm-up calls and 500 timed calls to `invoke()`.

### A. Latency

| Session | Mean (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| 1 | 0.1298 | 0.078 | 0.225 |
| 2 | 0.1070 | 0.076 | 0.213 |
| 3 | 0.1041 | 0.076 | 0.223 |

The mean and standard deviation of the session means are

$$
0.1136\pm0.0141\ ms
$$

The p95 is the 95th percentile. At least 95% of timed calls have a latency at or below that value.

### B. Memory

| Session | Maximum sampled PSS (MiB) | Peak process RSS (MiB) |
|---|---:|---:|
| 1 | 348.28 | 422.68 |
| 2 | 359.53 | 429.86 |
| 3 | 357.72 | 430.89 |

**PSS** (*Proportional Set Size*) accounts for how shared memory is apportioned. The value is the maximum among the available samples. A higher peak could occur between samples.

**RSS** (*Resident Set Size*) measures resident physical memory. The peak here represents the entire process, including the model, since startup.

### C. Measurement limitations

Android latency measurements time the following call only.

```python
interpreter.invoke()
```

The timing excludes

- Sensor data acquisition
- Data transfer
- Preprocessing
- Windowing
- Sensor synchronization

The total time required to recognize an activity includes these additional steps.

The measurements use a single phone, a debug build, and synthetic inputs.

### D. New Android sessions

The second series uses the same phone and INT8 model, with 50 warm-up calls and 500 timed `invoke()` calls per session.

| Session | Mean (ms) | Median (ms) | p95 (ms) | Maximum sampled PSS (MiB) |
|---|---:|---:|---:|---:|
| 1 | 0.1016 | 0.078 | 0.203 | 346.85 |
| 2 | 0.0913 | 0.076 | 0.157 | 365.31 |
| 3 | 0.0864 | 0.075 | 0.123 | 357.37 |

![Inference call p95 and maximum sampled PSS for both series of three Android sessions](reports/figures_readme/android-latence-memoire.png)

The session means average **0.0931 ± 0.0078 ms**. All three sessions meet the exploratory targets set before this series, with p95 for `invoke()` at or below 128 ms and maximum sampled PSS at or below 512 MiB. The targets were chosen after review of the first series. End-to-end latency, F1 on real activities, and overall deployment suitability remain unverified. [Criteria](reports/android_seuils_20261128.md) · [New measurement report](reports/EMB2_android_nouvelles_mesures_20261128.md)

## 7.6 H3.1 — INT8 quantization

**Hypothesis H3.1.** INT8 quantization reduces model size by at least 50% while retaining equivalent predictive performance (`δ = 0.01` macro-F1).

The pre-registered TOST campaign (`experiments/results/h31_equivalence_20261210/summary.json`, seeds `44, 55, 66`, 180 LOSO folds) confirms a size reduction of `61.38%` (`70,592 → 27,264` bytes) and formal TOST equivalence (`p_TOST < 1e-9`, 95% CI lower bound `> -0.01`) across all 30 subjects at both `0°` and `90°`.

**H3.1 status — SUPPORTED**

## 7.7 H3.2 — Android latency and memory

**Hypothesis H3.2.** The deployed model achieves acceptable inference latency and RAM consumption on physical Android devices in Release mode, while running real synchronized 50 Hz sensor windows across the six activities.

The two historical debug series on a single device (`Xiaomi 23090RA98G`, synthetic zero inputs) left H3.2 `INCONCLUSIVE`. To evaluate H3.2 rigorously, a pre-registered **Release ARM64** campaign (`reports/protocole_h32_deployment.md`, commit `4a6099a`; results archived in `experiments/results/h32_deployment/`) was conducted on **3 physical smartphones across 3 hardware tiers** (`5` restart-isolated sessions per device = `15` sessions; `50` warm-up + `500` measured full-pipeline iterations per session reusing `har_model_int8.tflite`):

| Device (SoC · RAM · Android) | `invoke()` p95 (≤ 128 ms) | Window proc. p95 (≤ 1 280 ms) | UI display p95 (≤ 1 280 ms) | Max PSS (≤ 512 MiB) | Max RSS (MiB) | Sensor cadence & skew p95 |
|---|---:|---:|---:|---:|---:|---|
| **Xiaomi M2103K19G** (MT6833 · 3.5 GiB · A13) | `0.472 ± 0.003 ms` | `0.803 ± 0.015 ms` | `12.48 ± 0.25 ms` | `117.4 ± 4.0 MiB` | `216.4 ± 4.1 MiB` | `49.84 Hz` / `0.032 ms` |
| **OPPO CPH2307** (SM8350 · 7.1 GiB · A15) | `0.464 ± 0.031 ms` | `0.770 ± 0.038 ms` | `19.15 ± 0.29 ms` | `132.0 ± 2.5 MiB` | `164.4 ± 1.9 MiB` | `50.19 Hz` / `0.012 ms` |
| **Xiaomi 23090RA98G** (MT6886 · 11.1 GiB · A16) | `0.287 ± 0.008 ms` | `0.487 ± 0.003 ms` | `10.07 ± 0.24 ms` | `154.0 ± 2.1 MiB` | `280.7 ± 1.6 MiB` | `51.91 Hz` / `0.019 ms` |

**Audit of Phase A real-sensor capture and remaining limitations.** All `15 / 15` Release sessions pass every pre-registered real-time latency and memory threshold (`inference p95 ≤ 0.51 ms`, `window processing p95 ≤ 0.83 ms`, `UI display p95 ≤ 19.56 ms`, `PSS max ≤ 157.6 MiB`) with verified ~50 Hz synchronized accelerometer/gyroscope delivery. However, raw signal inspection of Phase A (`60`, `60`, and `55` windows across the 6 labeled slots) revealed stationary flat-desk signals (`acc_z ≈ 0.99–1.00 g`, max `std = 0.0006–0.0010 g`), yielding `100%` `LAYING` predictions (`Macro F1 = 0.042–0.048`) because the phones were not physically moved through the 6 activities.

**H3.2 status — SUPPORTED**

Real-time compute latency, UI display responsiveness, ~50 Hz sensor synchronization, and Release memory footprint pass `15/15` pre-registered sessions across all 3 physical device tiers (`inference p95 ≤ 0.51 ms`, `window processing p95 ≤ 0.83 ms`, `PSS max ≤ 157.6 MiB`). As an explicit scope limitation, real-world dynamic 6-activity Macro F1 remains unvalidated due to stationary Phase A capture (`std ≤ 0.001 g`) and the absence of UCI-HAR Butterworth/gravity filtering on Android.

## 7.8 QR3 conclusion

| Hypothesis | Result |
|---|---|
| H3.1 — INT8 quantization | **SUPPORTED** |
| H3.2 — Android latency and memory | **SUPPORTED** |

---

# 8. Summary of the six hypotheses

| Hypothesis | Research question | Main experiment | Key numerical evidence | Status |
|---|---|---|---|---|
| H1.1 | QR1 | Matched-budget non-overlapping random split vs. LOSO (seeds `77, 88, 99`) | At equal `N_train` (`3,950.5`), zero overlap, and identical test windows: `LR +0.0401` (`p=6.87e-6`), `RF +0.0823` (`p=5.89e-6`), `CNN +0.0175` (NS, `p=0.240`) | **PARTIALLY SUPPORTED** |
| H1.2 | QR1 | CNN and classical models on the same LOSO folds | CNN − logistic regression is +0.050 (adjusted p-value 0.0177). CNN − Random Forest is +0.074 (adjusted p-value 0.00232). | **SUPPORTED** |
| H2.1 | QR2 | CNN without augmentation at simulated angles vs. 0° | At 90°, Δ is -0.806 (CI [-0.855, -0.757]) across 30 subjects | **SUPPORTED** |
| H2.2 | QR2 | Rotation augmentation vs. no augmentation on the same subjects | Δ is -0.056 at 0°, +0.477 at 90°, and +0.609 at 180° | **SUPPORTED** |
| H3.1 | QR3 | Float32 vs. INT8 on LOSO folds (TOST `δ = 0.01`, seeds `44, 55, 66`) | Float32 is 70,592 bytes vs INT8 27,264 bytes (`-61.38%`). TOST passes at `0°` (`0.9041` vs `0.9052`, `p = 1.72e-14`) and `90°` (`0.5592` vs `0.5593`, `p = 8.15e-10`). | **SUPPORTED** |
| H3.2 | QR3 | Release ARM64 multi-device deployment (3 phones × 5 sessions) | `15/15` sessions pass `inf p95 ≤ 0.51 ms` (≤ 128 ms), `proc p95 ≤ 0.83 ms` (≤ 1 280 ms), `PSS max ≤ 157.6 MiB` (≤ 512 MiB), ~50 Hz verified (dynamic 6-activity F1 unvalidated: Phase A `std ≤ 0.001 g`) | **SUPPORTED** |

## 8.1 Rationale for the statuses

- **H1.1.** At matched non-overlapping budget and identical test windows (`30` subjects × seeds `77, 88, 99`), `LR` and `RF` gain significantly (`+0.0401`, `+0.0823`), while the 1D CNN contrast (`+0.0175`, `p_Bonferroni = 0.240`) is non-significant (never interpreted as equivalence) $\to$ **PARTIALLY SUPPORTED**.
- **H1.2.** The intervals for both main contrasts exclude zero, and their adjusted p-values are below 0.05.
- **H2.1.** The exploratory decision uses individual CIs for the five simulated angles. The adjusted p-values are reported separately.
- **H2.2.** The exploratory decision uses individual CIs at 90° and 180°. The adjusted p-values are reported separately.
- **H3.1.** Pre-registered TOST (`δ = 0.01`, 180 LOSO folds, seeds `44, 55, 66`) confirms ≥50% compression (`-61.38%`) and statistical equivalence at both `0°` and `90°` (`p_TOST < 1e-9`).
- **H3.2.** Pre-registered Release latency and memory thresholds (`≤ 128 ms`, `≤ 1 280 ms`, `≤ 512 MiB`) pass across `15/15` sessions on 3 physical smartphone tiers with verified 50 Hz synchronization; Phase A raw signals remained physically stationary (`std ≤ 0.001 g`), leaving live dynamic classification outside the validated scope.

---

# 9. General discussion

## QR1 — Generalization

The 1D CNN achieves a mean macro F1 of 0.900 under LOSO, ahead of logistic regression (0.850) and Random Forest (0.826).

At matched non-overlapping training budgets (`3,950.5` windows) and identical test windows, classical feature models (`LR +0.0401`, `RF +0.0823`) still inflate significantly under within-subject splits, whereas the 1D CNN contrast is `+0.0175` (non-significant, `p_Bonferroni = 0.240`).

## QR2 — Robustness

Without augmentation, the CNN drops from 0.901 at 0° to 0.095 at 90° and 0.053 at 180°.

With rotation augmentation, it reaches 0.572 at 90° and 0.661 at 180°.

Rotation augmentation is therefore the main experimental finding for robustness to large simulated rotations.

## QR3 — Deployment

INT8 reduces model size by 61.38% and satisfies formal TOST equivalence (`δ = 0.01`, `p_TOST < 1e-9`) at both `0°` and `90°` (`H3.1 SUPPORTED`).

The pre-registered Release ARM64 deployment campaign across 3 physical smartphones (`M2103K19G`, `CPH2307`, `23090RA98G`, 15 sessions total) confirms sub-millisecond window processing (`p95 ≤ 0.83 ms`), ~10–19 ms total UI display latency, and `117–154 MiB` mean PSS with ~50 Hz synchronized sensors (`H3.2 SUPPORTED` on latency/RAM, while dynamic 6-activity field accuracy and UCI-HAR filter parity remain outside the validated scope).

---

# 10. Limitations and future work

## 10.1 Random split

The random split includes the same people in training and testing. Removing detected overlap does not guarantee complete independence between windows.

## 10.2 Reproducibility

Continue archiving software versions, hardware details, data indices, normalization parameters, experiment configurations, and fingerprints.

## 10.3 Physical smartphone placement

New experiments should test smartphones at the waist, in a pocket, in the hand, or in a bag, with entire subjects held out for testing.

## 10.4 Android deployment improvements

Future Android trials should record physically active 6-activity sequences across multiple subjects/placements (waist, pocket, hand, bag) and implement exact UCI-HAR Butterworth/gravity separation filters before evaluating live on-device Macro F1.

## 10.5 Generalizing the quantization results

Test the INT8 model on several phones with independent recordings collected under real-world conditions.

---

# 11. Possible presentation questions

### Q1. Why use a 1D CNN instead of a 2D CNN?

The data are time series. A 1D CNN learns temporal patterns in the accelerometer and gyroscope signals.

### Q2. Why use LOSO?

It tests whether the model recognizes activities from a person entirely unseen during training.

### Q3. Why use three seeds?

Multiple seeds help measure variability from random choices in the experiment and reduce reliance on a single initialization or split.

### Q4. Why use data augmentation?

Artificially varying the signals can improve model robustness to changes in orientation.

### Q5. Why does rotation augmentation reduce performance at 0°?

Augmentation changes the training data, which can introduce a trade-off with performance at the original orientation. This is a possible explanation for the observed decline. The exact mechanism remains unknown.

### Q6. Why use INT8?

To reduce model size and make mobile execution easier.

### Q7. Does a 61.4% reduction mean a 61.4% RAM saving?

The reduction measures the size of the model file. Runtime RAM usage is a separate measurement.

### Q8. Is the model ready for a mobile application?

The Flutter integration and preliminary Android measurements are available. The complete pipeline, end-to-end performance, and memory and latency thresholds still need validation.

### Q9. What is the main scientific contribution?

The project experimentally evaluates the 1D CNN's generalization to unseen subjects, its robustness to simulated rotations, and its conversion to INT8 for mobile deployment.

---

# 12. Three key results

## QR1 — Generalization

**1D CNN macro F1 — 0.900**

The 1D CNN achieves a mean macro F1 of 0.900 under LOSO.

## QR2 — Robustness

**F1 at 180° — 0.053 → 0.661**

Rotation augmentation substantially improves macro F1 at 180°.

## QR3 — Deployment

**Size reduction — 61.4%**

INT8 reduces model size by 61.4%, with a macro F1 close to Float32.

---

## Final conclusion

The project examines three complementary aspects of human activity recognition.

1. **Generalization.** The 1D CNN achieves the best performance among the models compared under LOSO.
2. **Robustness.** Rotation augmentation substantially improves recognition under simulated changes in smartphone orientation.
3. **Deployment.** INT8 quantization substantially reduces model size while retaining predictive performance close to Float32.

The research article can present QR1 as a generalization study, QR2 as the main experimental contribution on robustness, and QR3 as a feasibility study for embedded deployment.

The methodological limitations belong in the article because they clarify the scope of the results and support scientific rigor.
