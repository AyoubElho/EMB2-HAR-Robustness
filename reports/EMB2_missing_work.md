> **Mise à jour :** les nouvelles campagnes LOSO et aléatoire purgée sont analysées dans [EMB2_experiences_supplementaires.md](EMB2_experiences_supplementaires.md). Le texte ci-dessous constitue un état historique et peut décrire des travaux désormais terminés ; trois mesures Android préliminaires sont détaillées dans [EMB2_benchmark_android.md](EMB2_benchmark_android.md) ; leur acceptabilité reste indéterminée.

# EMB-2 — prioritized work before submission

This list reflects the read-only audit snapshot in `EMB2_requirement_audit.md`; it does not authorize stopping or restarting the active process.

## P0 — Protect and complete the controlled CNN campaign

- Let the existing process finish. Its expected grid is 30 subjects × 3 seeds × 6 strategies × 6 angles = 3,240 rows. The audit snapshot had 438 unique expected rows and 2,802 missing. Counts change while it runs.
- On completion, independently enumerate the Cartesian grid, check duplicates and unexpected keys, inspect logs and histories, and compare JSON, CSV and all subject-first summary groups. Missing results do not by themselves prove a failed training. Preserve raw outputs and configurations.
- Use per-subject paired differences after averaging seeds; report confidence intervals and all angles, predefine the primary contrast and acknowledge any post-hoc comparisons. Seeds affect the validation split as well as initialization. Report unaugmented accuracy together with each robustness improvement.
- Do not pool incompatible earlier campaigns, whose angle grids or training protocols differ. Record current code hashes, environment and fold manifests for future runs.

## P0 — Establish device and preprocessing validity

- Preserve an evaluation set of users and labeled trials unseen in development; include waist and at least one real alternative placement, repeated activities, phone model, OS, setup and placement. If a physical-placement study is infeasible, label that professor requirement unfulfilled; UCI-only rotations cannot replace it. A separate suitable multi-position dataset is a complementary option, with its own sensor differences.
- Replay identical captured windows through Python and Flutter, compare raw axes/units, model normalization, quantized tensors and predictions; quantify actual sensor rate, synchronization, dropped windows and filtering mismatch. The app currently requests 50 Hz and samples latest values, without reproducing UCI's full preprocessing.
- For the real target device, retain measurements with clearly defined timing boundary, warm-up, repetitions and mean/median/p95; measure process baseline and peak RAM separately from model bytes. Report labeled accuracy and macro-F1, per activity and placement, with user-level uncertainty. A historical single 3.7 ms display is not a latency distribution.

## P1 — Make the report publication-ready after completion

- Replace the provisional snapshot in both report and audit with verified final campaign results, including subject-paired strategy comparisons, per-class F1 and confusion matrices, failure modes, and a clear explanation of the equal-budget protocol. Preserve pilot and main campaign distinctions.
- Test INT8 versus float over multiple held-out subjects and rotations against ground truth; report agreement and each format's F1 separately. The exported model used a different training budget from the active campaign; re-export a chosen model only after an independent selection protocol is specified.
- If quantifying random-split optimism is important, run a separate, clearly labeled, identical-model/window random split with exactly matched training settings. Window overlap can leak closely related segments; that baseline does not substitute for LOSO.
- Archive split membership, source revision, environment, device metadata and commands. Reconcile `reports/protocole.md` with the current fixed-budget implementation without erasing historical context; note that historical source provenance is unavailable in this copy.

## P2 — Extend only if needed

- Consider held-out 3D orientation perturbations and multiple-position data, with physical justification, rather than assuming a Z rotation captures position.
- Evaluate latency/energy on a representative device fleet if the target application requires it. Add calibration and user diversity appropriate to the intended use.
