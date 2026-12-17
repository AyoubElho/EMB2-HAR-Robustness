# Protocole Préenregistré — Évaluation Formelle d'Équivalence H3.1 (Float32 → INT8)

**Date de préenregistrement :** 2026-12-10 (figé avant toute exécution de `src/h31_equivalence_experiment.py`)  
**Script expérimental :** `src/h31_equivalence_experiment.py`  
**Dossier de sortie :** `experiments/results/h31_equivalence_20261210/`

## 1. Motivation
L'analyse historique (`experiments/results/fair_analysis_v1/analysis.json`, graines `11, 22, 33`) avait classé **H3.1** en `PARTIALLY SUPPORTED` pour deux raisons méthodologiques :
1. Aucune marge d'équivalence ($\delta$) n'avait été préenregistrée avant d'observer l'intervalle de confiance à `0°`.
2. La parité sous rotation (`90°`) n'avait été vérifiée que sur un seul sujet (`95,4 %` d'accord sur le sujet 1) et non sur les 30 sujets LOSO.

Les résultats historiques (`fair_loso_quantization_v1`, `fair_analysis_v1`) sont conservés intacts. Ce protocole définit une **nouvelle campagne indépendante** avec des graines inédites et des critères d'acceptation fixés *a priori*.

## 2. Plan expérimental figé
- **Jeu de données :** UCI-HAR (`../UCI HAR Dataset`), 30 sujets, 10 299 fenêtres ($128 \times 6$ canaux à 50 Hz), 6 classes.
- **Validation :** Leave-One-Subject-Out (LOSO) strict sur les 30 sujets (`23` train / `6` validation / `1` test).
- **Graines indépendantes :** `[44, 55, 66]` (90 plis LOSO par régime, distinctes des graines `11, 22, 33`).
- **Régimes d'entraînement (CNN 1D `make_cnn`) :**
  1. `none` : entraînement sans augmentation, `5` époques, `batch_size = 128`.
  2. `rotation` : augmentation aléatoire par rotation autour de l'axe Z (`50 %` des fenêtres d'entraînement uniquement, avant standardisation), `5` époques, `batch_size = 128`.
- **Standardisation et calibration INT8 :**
  - `ChannelStandardizer` ajusté uniquement sur les 23 sujets d'entraînement.
  - Conversion TFLite Float32 (`float32.tflite`) et INT8 complet (`int8.tflite`, `OpsSet.TFLITE_BUILTINS_INT8`, entrées/sorties `int8`) calibrée exclusivement sur `256` fenêtres d'entraînement standardisées.
- **Angles d'évaluation sur le sujet de test :** `0°` et `90°` (pour Keras, TFLite Float32 et TFLite INT8).

## 3. Critères d'acceptation préenregistrés (fixés avant exécution)
- **Unité statistique :** $n = 30$ sujets (moyenne des 3 graines `44, 55, 66` par sujet, $df = 29$).
- **Marge d'équivalence / non-infériorité :** $\delta = 0{,}01$ en F1 macro, seuil $\alpha = 0{,}05$.
- **Test TOST (Two One-Sided Tests) apparié** sur $d_s = \text{F1}_{\text{INT8}, s} - \text{F1}_{\text{Float32}, s}$ :
  - $H_{01} : \mu_d \le -\delta$ vs $H_{11} : \mu_d > -\delta$ ($p_1$)
  - $H_{02} : \mu_d \ge +\delta$ vs $H_{12} : \mu_d < +\delta$ ($p_2$)
  - Équivalence validée si $p_{\text{TOST}} = \max(p_1, p_2) < 0{,}05$ **et** borne inférieure de l'IC à 95 % bilatéral $> -0{,}01$.
- **Critère de compression :** `bytes_int8 <= 0.50 * bytes_float32` (réduction $\ge 50\,\%$).

### Règle de décision finale pour H3.1
- **`SUPPORTED`** si et seulement si **tous** les critères suivants sont satisfaits :
  1. Réduction de taille $\ge 50\,\%$ (`bytes_int8 / bytes_float32 <= 0.50`).
  2. À `0°`, TOST significatif ($p_{\text{TOST}} < 0{,}05$) et IC 95 % $> -0{,}01$ pour `none` et `rotation`.
  3. À `90°` sous régime `rotation` (modèle robuste déployé), TOST significatif ($p_{\text{TOST}} < 0{,}05$) et IC 95 % $> -0{,}01$.
- **`PARTIALLY SUPPORTED`** si la compression et l'équivalence à `0°` passent, mais que `90°` sous `rotation` échoue au TOST.
- **`NOT SUPPORTED`** si la compression $< 50\,\%$ ou si l'équivalence à `0°` échoue.
