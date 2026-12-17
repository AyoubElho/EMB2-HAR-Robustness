> **Mise à jour :** les campagnes ultérieures sont détaillées dans [EMB2_experiences_supplementaires.md](EMB2_experiences_supplementaires.md), [EMB2_h11_matched_20261217.md](EMB2_h11_matched_20261217.md) (`H1.1 PARTIALLY SUPPORTED` à budget et test identiques sans chevauchement), [EMB2_h31_equivalence_20261210.md](EMB2_h31_equivalence_20261210.md) (`H3.1 SUPPORTED` via TOST préenregistré), et [EMB2_h32_deployment_20261217.md](EMB2_h32_deployment_20261217.md) (`H3.2 SUPPORTED` pour les seuils latence/RAM sur 3 smartphones physiques en build Release ARM64, avec limite explicite sur l'absence de mouvement dynamique en Phase A). Le texte ci-dessous constitue l'instantané historique d'audit du 27 novembre 2026 ; les mesures Android préliminaires sont conservées dans [EMB2_benchmark_android.md](EMB2_benchmark_android.md).

# EMB-2: Subject-Independent Human Activity Recognition under Simulated Sensor Reorientation

**Evidence-based scientific report — provisional CNN campaign, audit snapshot 27 November 2026**

## Abstract

Wearable activity recognition must cope with unseen people and changes in device orientation. We audit a discriminative human activity recognition pipeline using UCI-HAR inertial windows, with an external leave-one-subject-out (LOSO) split and an internal subject-separated validation split. The completed baseline campaign covers 30 subjects, three seeds and six simulated Z-axis rotations. At 0° the subject-averaged macro-F1 is 0.850 ± 0.094 for logistic regression and 0.826 ± 0.100 for a random forest; at 90° it falls to 0.154 ± 0.018 and 0.100 ± 0.067, respectively. Standard deviations are across subject means after averaging seeds. A prior three-subject CNN pilot suggests substantially better 90° performance with rotation augmentation (0.693 ± 0.046 versus 0.081 ± 0.022 without augmentation), but its augmented conditions used more training windows and the sample is too small for a general claim. A new fixed-budget 30-subject campaign was running at the audit snapshot and was incomplete. A pre-specified single-fold CNN export produced 70,592-byte float32 and 27,264-byte INT8 TFLite files; on 347 windows of one held-out subject, both achieved macro-F1 0.997 at 0° and predicted the same classes as Keras. At 90°, INT8/Keras agreement fell to 95.4%. A Flutter prototype contains an INT8 interpreter and sensor acquisition, but no reproducible labeled mobile evaluation was found. Synthetic rotations do not establish robustness to physical repositioning. Results support subject-independent baseline performance and reveal a severe simulated orientation shift; they do not yet establish a general augmentation effect or device readiness.

**Keywords:** human activity recognition; subject-independent evaluation; LOSO; inertial sensors; orientation shift; data augmentation; INT8; embedded inference.

## 1. Introduction

Smartphone inertial measurements can support automatic recognition of common activities without continuous video. A useful system must work for a new person and for sensor orientations that differ from those encountered during development. These are distinct generalization questions: between-person differences affect movement and physiology, while sensor reorientation changes the coordinates of the same physical vectors. Placement changes can additionally alter the motion itself and cannot generally be represented by a rigid rotation.

The project asks whether an embedded discriminative HAR model generalizes to unseen subjects and sensor orientation or displacement, and whether targeted augmentation reduces any gap. Evaluation by subject is essential because neighboring windows and recordings from the same person are correlated [2,3]. This report contributes an audit of the actual code and artifacts, a completed subject-level baseline and angle analysis, a clearly labeled exploration of augmentation, and an examination of the quantization and mobile evidence. It does not treat incomplete experimental work as a completed study.

## 2. Related work

Inertial HAR commonly combines accelerometer and gyroscope measurements with supervised classification; convolutional and recurrent models learn representations directly from sensor sequences [4]. Grouping validation by person addresses subject-specific bias, and the effect of overlapping windows depends on the split protocol [2,3]. These published results motivate the split here; they are not measurements of this project.

Sensor orientation and body location affect the input distribution. Rotation-invariant representations and orientation-aware multi-sensor models have been studied, including recent work on independent sensor orientations [5]. Explicit physical constraints can make synthetic transformations more plausible [6]. Noise, scaling, rotations and other time-series transformations are standard augmentation families, but their utility depends on the physical signal and task [7,8]. Recent work has also explored generating inertial signals from pose sequences [9]. Sampling-rate differences are a separate source of domain shift relevant to mobile deployment [10]. Recent surveys and benchmark work also examine shifts due to device, position and users [15,16]. PAMAP2 provides a possible multi-position alternative, with measurements at wrist, chest and ankle, though these are not the same as moving a phone among everyday placements [11].

Integer quantization can reduce model size and enable integer inference, but its effects depend on calibration and implementation [12,13]. Model agreement with the float network measures conversion fidelity, not correctness against ground truth. On-device latency and memory must be measured on the target runtime rather than inferred from file size.

## 3. Dataset and preprocessing

### 3.1 Dataset

The implementation reads the official **UCI Human Activity Recognition Using Smartphones** inertial files [1]. Thirty volunteers, aged 19–48, performed six scripted activities while wearing a Samsung Galaxy S II on the waist. The activity labels are walking, walking upstairs, walking downstairs, sitting, standing and lying. The official dataset contains 10,299 windows: 7,352 in the original training partition and 2,947 in its test partition. The project concatenates these partitions and re-splits by subject; it does not use the official split as its final evaluation.

Each input is a 128 × 6 sequence: total acceleration XYZ in g followed by body angular velocity XYZ in rad/s. Acquisition was 50 Hz, yielding 2.56 s windows with 50% overlap. Signals have already undergone filtering and windowing in the released dataset. The repository's `reports/exploration/summary.json` records 10,299 windows, 30 subjects, six activities and no missing values or exact duplicate windows. Counts per class are 1,722, 1,544, 1,406, 1,777, 1,906 and 1,944 in the order above. Lack of exact duplicate windows does not make overlapping windows independent.

UCI-HAR is appropriate for a reproducible subject-independent smartphone benchmark because identities, labeled windows and both sensor modalities are available. Its fixed waist position and controlled activities constrain external validity: it does not supply a controlled waist-to-pocket, hand or bag repositioning comparison. A rotation of the recorded coordinates cannot reproduce different body dynamics or attachment.

### 3.2 Subject split and scaling

`src/preprocessing.py` selects one test subject, then randomly assigns approximately 20% of the 29 remaining subjects to validation: six validation subjects and 23 training subjects. Test, validation and fitting subjects are disjoint in the current implementation. For each fold and seed, per-channel means and standard deviations are fitted over training windows and timesteps only. The resulting parameters transform training, validation and test windows. The logistic pipeline additionally fits its own feature standardizer on training features. The held-out subject is not used by these fitting steps or by validation-loss callbacks. Because seeds change the validation subject selection, seed variation combines training initialization and partition variation.

This code-level finding does not prove that every historical artifact was generated from the current source revision: the repository copy has no Git history, source hashes or saved fold manifests. Earlier reports and result configurations support the stated protocol, but cannot establish that hyperparameters were never influenced by inspecting past held-out results. We therefore distinguish methodological design from independently auditable provenance.

## 4. Methodology

### 4.1 LOSO and metrics

The external evaluation loops over test subjects. For each subject, a seed determines the internal subject split and model randomness. A full campaign uses seeds 11, 22 and 33. Each test window has an activity label; accuracy, macro precision, macro recall, macro-F1 and a fixed six-class confusion matrix are recorded. Macro-F1 is the unweighted mean of six class-specific F1 scores; absent classes receive zero via `zero_division=0`. Results are aggregated by averaging seeds within each subject and then averaging subject means. The reported SD is the **sample** standard deviation over subject means, not over all windows or 90 subject–seed rows. The code also writes seed-level summaries.

Subject separation avoids direct overlap of one person's windows across model fitting and test. This is not a random-window baseline, and no such controlled baseline was found. Comparing the results to unrelated random-split numbers would conflate model, data split and training choices. The completed baselines provide a subject-independent result, but no causal estimate of the random-split-to-LOSO gap.

### 4.2 Baseline models

Both baseline classifiers use 30 features: per-channel mean, standard deviation, minimum, maximum and root mean square, extracted from standardized windows. Logistic regression uses a feature-level standard scaler and `max_iter=1000`. Random forest uses 100 trees and `min_samples_leaf=2`. Both receive a seed; the forest is parallelized. For each test rotation, features are recalculated after rotating and standardizing the test window. The completed campaign contains 30 × 3 × 2 × 6 = 1,080 rows, with no duplicate combinations. Since the baseline `config.json` has no source version hash, configuration and contemporaneous protocol are stronger evidence than an assumption that the current file is a byte-identical historic snapshot.

### 4.3 CNN architecture and optimization

The discriminative CNN in `src/models.py` receives a 128 × 6 tensor. It has Conv1D(32, kernel 7, same padding, no bias), batch normalization, ReLU and max-pooling by two; Conv1D(64, kernel 5) followed by the same normalization, activation and pooling; global average pooling; a 64-unit ReLU dense layer; dropout 0.25; and a six-way softmax. It uses sparse categorical cross-entropy, Adam [14] with initial learning rate 0.001 and batch size 128. The fixed-budget campaign trains five epochs per condition and can reduce the learning rate on validation-loss plateaus. The general helper also supports early stopping and best-weight restoration; the fixed-epoch campaign disables early stopping.

### 4.4 Orientation simulation and training augmentation

For an angle θ, both the acceleration and gyroscope vectors are transformed by the same rigid rotation matrix around their Z axis, leaving the Z component unchanged. Rotation is applied in signal units **before** channel standardization. Test angles are 0°, 15°, 30°, 45°, 90° and 180°. The choice explores one orientation axis and positive evaluation angles; it does not encompass the three-dimensional orientation group or physically moving the phone.

Six main training strategies are implemented: none; additive Gaussian noise with standard deviation 0.01 per channel in the corresponding sensor units; a common per-window scaling factor sampled uniformly from 0.9 to 1.1; a shared per-window rigid Z rotation sampled uniformly from −180° to 180°; noise plus scaling; and all three transformations combined. In the current fixed-budget campaign, half the training windows are selected once without replacement and transformed; the total number of windows and nominal epochs remain equal across strategies. Noise, scaling and rotation are composed in implementation order. Validation and test windows are never training-augmented; test rotation is an explicit controlled perturbation. Additional code supports time shifts, smaller 3D rotations, per-axis gain and per-sensor magnitude changes, but these are not part of the six default campaign conditions and are not evidence of physical placement evaluation.

The older three-subject pilot is not the same protocol: the contemporaneous project report states augmented conditions concatenated transformed copies and thus used twice the training windows per epoch. Its five-epoch limit and different number of updates make a causal comparison with the unaugmented condition problematic. No attempt is made to pool this pilot with the new campaign.

### 4.5 Quantization and mobile implementation

`src/export_tflite.py` trains a pre-specified subject-1, seed-11 rotation-augmented model, stores Keras and float TFLite artifacts, and performs full integer post-training quantization with 256 representative **training** windows, INT8 built-in operations, and INT8 input/output. The export training helper concatenates transformed and original training windows and permits early stopping: it is a different training regime from the fixed-budget campaign. The input has batch shape 1 × 128 × 6 and output has 1 × 6 class scores; float export uses float32 I/O, integer export uses INT8 I/O. Both formats use the exported per-channel normalization parameters.

The Flutter native implementation loads `assets/har_model_int8.tflite`, checks tensor types, sizes and quantization parameters, and calls `invoke()`. It requests accelerometer and gyroscope data at 20 ms intervals; the latest samples are combined on a 20 ms timer, acceleration is divided by 9.80665, and 128-sample windows advance by 64 samples. The app normalizes, quantizes, invokes and dequantizes, and can log a selected reference class, placement, prediction and timing. Freshness checks do not establish timestamp alignment or reproduce UCI signal filters. A debug APK exists and an older project report describes an Android 16 smoke test, but no raw trial or benchmark log was found in the repository.

## 5. Experimental setup and provenance

Results come from `experiments/results/baselines_loso_30sujets_3graines`, `experiments/results/ablation_pilote_3sujets_3graines`, and the specified artifact reports. The active CNN campaign is `experiments/results/loso_cnn_complet_budget_egal`; its configuration specifies 30 subjects, three seeds, six strategies, six angles, five epochs and batch size 128. At 19:36:26 Africa/Casablanca on 27 November 2026, a read-only snapshot contained 438 unique evaluations of 3,240 expected; 2,802 were missing, with no duplicates or unexpected combinations. Only seed 11 had recorded rows. The process was active; unfinished combinations are not known failures. No campaign CSV or summary had yet been generated, so their consistency cannot be checked. This snapshot is not a final campaign result.

The current host identifies as Linux x86-64 on an Intel Core i3-1115G4; its identity does not establish where every older measurement was made. `requirements.txt` pins NumPy 2.0.2, scikit-learn 1.7.2, matplotlib 3.11.2, tensorflow-cpu 2.19.1 and pytest 9.2.0; `requirements-lock.txt` contains a fuller historical environment. The dataset source and output configuration are recorded, but no source commit or environment capture is stored for each historical run. The results JSON and CSV for the complete baselines and pilot were checked row by row, and their summary mean and sample SD were recalculated from the CSV. Archived raw confusion matrices enable additional analysis.

## 6. Results

### 6.1 Completed baseline LOSO and simulated rotation

Table 1 reports macro-F1 as the mean ± sample SD across 30 subject means, each first averaged across three seeds. Drops are absolute macro-F1 points, not relative percentages.

| Test angle | Logistic regression | Random forest |
|---:|---:|---:|
| 0° | 0.850 ± 0.094 | 0.826 ± 0.100 |
| 15° | 0.661 ± 0.115 | 0.690 ± 0.109 |
| 30° | 0.441 ± 0.103 | 0.553 ± 0.100 |
| 45° | 0.330 ± 0.038 | 0.440 ± 0.067 |
| 90° | 0.154 ± 0.018 | 0.100 ± 0.067 |
| 180° | 0.052 ± 0.005 | 0.059 ± 0.012 |

**Table 1.** Completed subject-independent baseline campaign. Source: baseline `results.json`; the corresponding `summary.json` was independently checked.

The mean decrease from 0° to 90° is 0.697 for logistic regression and 0.726 for random forest (differences calculated before rounding). Both achieve useful unrotated subject-independent results in this dataset, while their performance deteriorates sharply under this synthetic coordinate perturbation. This does not identify a physically plausible distribution of phone orientations in everyday use. The spread among subject means shows that aggregate performance hides between-person variation.

![Baseline subject-level macro-F1 across simulated angles.](figures/emb2_baseline_rotation.png)

**Figure 1.** Baseline subject mean and sample SD after seed averaging. Error bars describe subjects rather than a confidence interval.

### 6.2 Exploratory CNN augmentation pilot

Table 2 presents subject means for only subjects 1–3, each with three seeds and at most five epochs. The historical augmented conditions used twice the training windows; differences are descriptive and confounded by training budget.

| Strategy | 0° | 15° | 30° | 45° | 90° | 180° |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.946 ± 0.067 | 0.887 ± 0.090 | 0.687 ± 0.089 | 0.575 ± 0.086 | 0.081 ± 0.022 | 0.046 ± 0.005 |
| Noise | 0.951 ± 0.070 | 0.847 ± 0.118 | 0.690 ± 0.078 | 0.620 ± 0.086 | 0.097 ± 0.031 | 0.046 ± 0.005 |
| Scaling | 0.949 ± 0.072 | 0.884 ± 0.117 | 0.685 ± 0.086 | 0.605 ± 0.090 | 0.097 ± 0.017 | 0.046 ± 0.005 |
| Rotation | 0.932 ± 0.050 | 0.895 ± 0.084 | 0.723 ± 0.057 | 0.720 ± 0.069 | 0.693 ± 0.046 | 0.814 ± 0.112 |
| Noise + scaling | 0.949 ± 0.073 | 0.886 ± 0.117 | 0.686 ± 0.083 | 0.616 ± 0.078 | 0.100 ± 0.020 | 0.046 ± 0.005 |
| Combined | 0.932 ± 0.050 | 0.902 ± 0.077 | 0.727 ± 0.050 | 0.713 ± 0.082 | 0.698 ± 0.057 | 0.803 ± 0.125 |

**Table 2.** Three-subject exploratory CNN pilot, mean ± sample SD of subject means. Source: `ablation_pilote_3sujets_3graines/results.json`.

At 90°, combined augmentation has the largest observed pilot mean (0.698), closely followed by rotation (0.693); at 180°, rotation is highest (0.814). Thus there is no single best strategy across angles. At 0°, the rotation mean is approximately 0.015 below no augmentation; at 90°, it is approximately 0.613 higher. These are pilot differences, not an unbiased effect estimate: there are only three subjects, the augmented training budget differs and no confidence interval or significance test was calculated. The apparent benefit motivates, but cannot replace, the ongoing matched-budget experiment.

![Exploratory CNN pilot by augmentation condition.](figures/emb2_cnn_pilot_rotation.png)

**Figure 2.** Six strategy means in the historical three-subject pilot. Different update budgets limit interpretation.

### 6.3 Quantization and host deployment measurements

The pre-specified export evaluates 347 windows from subject 1. Classification metrics and model agreement are separate quantities:

| Test | Keras macro-F1 | Float TFLite macro-F1 | INT8 macro-F1 | INT8 agreement with Keras |
|---|---:|---:|---:|---:|
| 0° | 0.997 | 0.997 | 0.997 | 100.0% |
| 90° | 0.761 | 0.761 | 0.797 | 95.4% |

**Table 3.** Single subject and seed, descriptive only. Sources: `artifacts/export_rotation_sujet1/export_report.json` and `rotation_parity_exploratory.json`. Agreement compares predicted labels; macro-F1 compares each model with ground truth. A higher INT8 score at 90° in this single sample is not evidence that quantization improves robustness.

Float TFLite is 70,592 bytes and INT8 is 27,264 bytes: a 61.4% reduction (2.59× smaller). Both app model assets match the corresponding `export_rotation_sujet1` model SHA-256 hashes. `preprocessing_config.json` and labels must remain paired with the model. At 0°, the export confusion matrix contains one mistake in 347 windows. At 90°, the Keras confusion matrix in the host benchmark shows 33 of 47 sitting windows predicted as lying, and 23 of 53 standing windows as lying. This example suggests posture confusion under the tested rotation; it is not a population-wide error characterization.

An existing separate CPU-host benchmark reports 50 warm-up and 500 timed iterations: float TFLite mean/median/p95 = 0.061/0.054/0.103 ms, INT8 = 0.043/0.043/0.064 ms, and Keras = 12.174/11.489/17.717 ms. It records INT8 process RSS change 4,268,032 bytes and peak process RSS 641,277,952 bytes. These are host process metrics, include runtime context and are not model-only RAM or Android measurements. A different export script reports 0.250 ms float and 1.743 ms INT8 per window including its loop and I/O; timing boundaries and implementations differ, so the two sets should not be directly ranked. Neither is an on-device performance claim.

The earlier report records a single 3.7 ms value displayed during an Android 16 smoke test, but the raw trial record is not available in the repository. It is a reported observation, not a reproducible device benchmark. No labeled on-device accuracy, latency distribution, device RAM or structured real-placement results were found.

## 7. Discussion

**Unseen subjects.** The complete baseline campaign demonstrates measurable generalization to held-out UCI-HAR subjects under the original waist condition, with subject-mean F1 near 0.85 and 0.83. It does not establish a random-split inflation amount because no comparable random-split experiment was found. The CNN population result remains incomplete.

**Rotation and augmentation.** The baseline degradation is large and angle dependent. The older CNN pilot is consistent with the hypothesis that rotation-containing augmentation can reduce a simulated Z-axis gap, while preserving much of its 0° performance. However, unequal updates, the small sample, strategy selection after inspection and the restricted transformation prevent a causal or general statement. The final evaluation should pair strategies on the same external subject and seed, average seeds within subject, report paired differences and subject-level uncertainty, and distinguish prespecified from exploratory comparisons. Seeds share subjects and much training data and must not be treated as independent new people. Overlapping windows also preclude treating every window as an independent experimental unit.

**Deployment.** A compact full-integer artifact and an application inference path exist. The project has not established mobile suitability: a model file is not the total application memory, and a host benchmark does not capture Android scheduling, thermal state, sensor preprocessing or end-to-end latency. UCI's recorded, filtered windows and the app's unsynchronized latest-sample stream have a potential domain mismatch. A meaningful device trial must compare the mobile preprocessing and predictions against a reference on identical recorded inputs and then measure labeled real-world performance. The requested device sampling rate is not proof of the delivered rate.

**Reproducibility.** Subject-wise splitting and saved per-fold rows are strengths, as are configuration files, fixed seeds and checkpointing. A missing Git history and absent fold manifests limit retrospective verification. The active checkpoint is written atomically per model; the final CSV and summary are generated only after the run completes. `reports/protocole.md` describes an earlier concatenation-based augmentation procedure, so the campaign configuration and present source must be read together rather than assuming all runs share one protocol.

## 8. Threats to validity and limitations

1. **Population and domain:** thirty adults, one waist-mounted phone, six scripted activities and a single dataset do not represent diverse users, devices or free-living behavior. No real repositioning has been tested.
2. **Transform validity:** a shared Z rotation changes coordinates, while actual placement alters orientation, attachment, movement transfer and potentially sensor characteristics. Only one rotation axis is evaluated; 0° and 180° are not representative of arbitrary 3D shifts.
3. **Selection and independence:** no archived preregistration or frozen code revision demonstrates that every design choice preceded all test inspection. Three seeds reuse subjects, and a three-person pilot cannot establish statistical significance.
4. **Experimental coverage:** full equal-budget CNN results, per-subject paired intervals, systematic per-class error analysis and a fair random-split comparison are not yet available. Existing confusion matrices make a future error analysis possible.
5. **Mobile evidence:** Android smoke-test documentation is not a labeled evaluation. No device latency distribution, peak memory, accuracy by placement or proven preprocessing parity exists. File compression is not RAM consumption.
6. **Artifact provenance:** current source and historical configurations may differ; the quantization export uses a different augmentation/training budget than the active five-epoch campaign. No `.git` history is present in the audited copy.

## 9. Conclusion and future work

Completed baseline LOSO shows reasonable performance on unseen UCI-HAR subjects at the original orientation but a substantial decline under synthetic rotation. The historical CNN pilot suggests a promising rotation augmentation hypothesis, with insufficient evidence to identify a universally best strategy. INT8 conversion yields a small file and high single-subject agreement, while generalization of quantized performance and mobile deployment remain unverified. The most direct next steps are to let the controlled campaign finish and validate its full grid, evaluate subject-paired effects, and run a labeled, independently sampled mobile study with explicit timing, memory and actual placements. These future experiments are not represented as completed results here.

## References

[1] D. Anguita et al., “A Public Domain Dataset for Human Activity Recognition Using Smartphones,” ESANN, 2013; dataset record: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

[2] A. Dehghani, T. Glatard and E. Shihab, “Subject Cross Validation in Human Activity Recognition,” 2019, [arXiv:1904.02666](https://arxiv.org/abs/1904.02666).

[3] A. Dehghani, O. Sarbishei, T. Glatard and E. Shihab, “A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors,” *Sensors*, 2019, [article](https://das-concordia.github.io/pdf/Dehghani_sensors2019.pdf).

[4] N. Y. Hammerla, S. Halloran and T. Plötz, “Deep, Convolutional, and Recurrent Models for Human Activity Recognition using Wearables,” 2016, [arXiv:1604.08880](https://arxiv.org/abs/1604.08880).

[5] S. Baek et al., “Rotation-Invariant Multi-IMU Activity Recognition under Independent Per-Location Orientation Shifts,” 2026, preprint, [arXiv:2608.15621](https://arxiv.org/abs/2608.15621).

[6] H. Ohashi et al., “Augmenting Wearable Sensor Data with Physical Constraint for DNN-Based Human-Action Recognition,” 2017, [paper](https://www.dfki.de/fileadmin/user_upload/import/9676_TSW2017_paper_9.pdf).

[7] T. T. Um et al., “Data Augmentation of Wearable Sensor Data for Parkinson's Disease Monitoring using Convolutional Neural Networks,” 2017, [arXiv:1706.00527](https://arxiv.org/abs/1706.00527).

[8] Q. Wen et al., “Time Series Data Augmentation for Deep Learning: A Survey,” 2020, [arXiv:2002.12478](https://arxiv.org/abs/2002.12478).

[9] P. Zolfaghari et al., “Sensor Data Augmentation from Skeleton Pose Sequences for Improving Human Activity Recognition,” 2024, [arXiv:2406.16886](https://arxiv.org/abs/2406.16886).

[10] T. Hasegawa, “Smartphone Sensor-based Human Activity Recognition Robust to Different Sampling Rates,” 2021, [arXiv:2101.00812](https://arxiv.org/abs/2101.00812).

[11] A. Reiss, “PAMAP2 Physical Activity Monitoring,” UCI Machine Learning Repository, 2012, [dataset](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring).

[12] B. Jacob et al., “Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference,” 2018, [arXiv:1712.05877](https://arxiv.org/abs/1712.05877).

[13] R. Krishnamoorthi, “Quantizing deep convolutional networks for efficient inference: A whitepaper,” 2018, [arXiv:1806.08342](https://arxiv.org/abs/1806.08342).

[14] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” 2014, [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).

[15] A. Chakma, A. Z. M. Faridee, I. Ghosh and N. Roy, “Domain Adaptation for Inertial Measurement Unit-based Human Activity Recognition: A Survey,” 2023, [arXiv:2304.06489](https://arxiv.org/abs/2304.06489).

[16] R. Adaimi and E. Thomaz, “Assessing Distribution Shift in Human Activity Recognition for Domain Generalization,” 2026, preprint, [arXiv:2606.24781](https://arxiv.org/abs/2606.24781).

---

## 10. Post-audit pre-registered follow-up campaigns (December 2026)

1. **H3.1 — Pre-registered TOST equivalence ([EMB2_h31_equivalence_20261210.md](EMB2_h31_equivalence_20261210.md)):** Using fresh held-out seeds (`44, 55, 66`) across all 30 UCI-HAR LOSO subjects (`180` folds), INT8 quantization reduces file size by `61.38%` (`70,592 → 27,264` bytes) and passes pre-registered TOST equivalence (`δ = 0.01`, `p_TOST < 1e-9`) at both `0°` (`0.9041` vs `0.9052`) and `90°` under rotation augmentation (`0.5592` vs `0.5593`), upgrading **H3.1** to **`SUPPORTED`**.
2. **H3.2 — Release ARM64 multi-device Android deployment ([EMB2_h32_deployment_20261217.md](EMB2_h32_deployment_20261217.md)):** Reusing `har_model_int8.tflite` without retraining under a pre-registered protocol (`reports/protocole_h32_deployment.md`), 15 restart-isolated Release sessions across 3 physical smartphones (`Xiaomi M2103K19G`, `OPPO CPH2307`, `Xiaomi 23090RA98G`) satisfy all pre-registered latency (`invoke()` p95 `0.287–0.472 ms` ≤ `128 ms`, full window processing p95 `0.487–0.803 ms` ≤ `1 280 ms`, total UI display p95 `10.07–19.15 ms`) and memory (`PSS max 117.4–154.0 MiB` ≤ `512 MiB`) thresholds with verified ~50 Hz synchronized accelerometer/gyroscope cadence. Under the initial scope of H3.2 (acceptable Android inference latency and RAM), **H3.2** is classified **`SUPPORTED`**, while explicitly documenting that raw Phase A signal inspection showed stationary flat-desk recordings (`acc_std ≤ 0.0010 g`, `Macro F1 = 0.042–0.048`), leaving live dynamic 6-activity accuracy unvalidated.
3. **H1.1 — Pre-registered matched-budget non-overlapping split comparison ([EMB2_h11_matched_20261217.md](EMB2_h11_matched_20261217.md)):** Using non-overlapping even-indexed windows (`even_idx`, `0` overlap edges), 3 fresh seeds (`77, 88, 99`), identical per-fold test windows (`57.2` mean), and identical class-stratified train/val budgets (`3,950.5` / `1,014.6` mean) across 30 subjects, `LR` (`+0.0401`, `p_Bonf = 6.87e-6`) and `RF` (`+0.0823`, `p_Bonf = 5.89e-6`) gain significantly from within-subject random splits, whereas the 1D CNN contrast is `+0.0175` (`95% CI [-0.0022, +0.0372]`, `p_Bonf = 0.240`, non-significant and never interpreted as equivalence). By the pre-registered model-divergence rule, **H1.1** is **`PARTIALLY SUPPORTED`**.
