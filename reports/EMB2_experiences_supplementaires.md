# EMB-2 — Résultats des expériences supplémentaires

Ce rapport décrit les expériences réalisées à partir de résultats enregistrés, sans extrapoler les rotations synthétiques à un déplacement physique. La campagne LOSO appariée a été vérifiée sur 30 sujets et trois graines, soit 90 plis ; les modèles et exports de chaque pli, leurs indices, normalisations, historiques, configurations et empreintes du code sont archivés. La campagne CNN historique de six augmentations est réutilisée pour H2.

Les moyennes ± écarts-types ci-dessous sont calculées sur 30 scores de sujet, chaque score étant d'abord moyenné sur trois graines, sauf indication contraire. Les IC t individuels à 95 % ne sont pas corrigés ; les valeurs p bilatérales sont corrigées par Bonferroni au sein de chaque famille de trois comparaisons. Les plis d'entraînement LOSO se chevauchent et les contrastes ont été examinés après exécution : les tests sont exploratoires et ne constituent pas une preuve confirmatoire.

## H1.1 — Aléatoire purgé et LOSO

La séparation aléatoire est stratifiée par activité, avec 20 % des fenêtres réservées au test. Le code retire de l'entraînement et de la validation les fenêtres adjacentes du même sujet ou celles pour lesquelles un recouvrement exact de demi-fenêtre est détecté entre partitions. Les mêmes sujets restent présents dans entraînement et test : cette évaluation est intra-sujet, contrairement à LOSO. Les frontières de tous les enregistrements ne sont pas connues ; la purge ne prouve pas l'indépendance totale des signaux. Les tailles d'entraînement et les fenêtres de test diffèrent entre protocoles, si bien que leurs écarts ne peuvent pas être attribués au seul découpage.

La première campagne aléatoire non purgée `random_split_v1` est conservée comme diagnostic de recouvrement, sans servir à la conclusion ci-dessous. La comparaison utilise `random_split_purged_v1` et les nouveaux plis `fair_loso_quantization_v1`.

| Modèle | Aléatoire purgé : F1 moyen ± ET sujets | LOSO : F1 moyen ± ET sujets | Différence appariée aléatoire − LOSO |
|---|---:|---:|---|
| logistic | 0.894 ± 0.063 | 0.850 ± 0.094 | +0.043 ± 0.046 ; IC [+0.026, +0.060] ; p corrigée 4.74e-05 |
| forest | 0.917 ± 0.047 | 0.826 ± 0.100 | +0.091 ± 0.078 ; IC [+0.062, +0.120] ; p corrigée 1.78e-06 |
| cnn | 0.859 ± 0.085 | 0.900 ± 0.116 | -0.042 ± 0.067 ; IC [-0.067, -0.017] ; p corrigée 0.00587 |

**Statut H1.1 : INCONCLUSIVE.** Les résultats sont descriptifs : la quantité de données d'entraînement du split aléatoire purgé est sensiblement plus faible. Effectifs (train/validation/test/exclus) par graine : {'11': {'train': 3029, 'validation': 1042, 'test': 2060, 'excluded': 4168}, '22': {'train': 2959, 'validation': 1074, 'test': 2060, 'excluded': 4206}, '33': {'train': 2976, 'validation': 1060, 'test': 2060, 'excluded': 4203}}.

## H1.2 — Comparaison de modèles sur plis communs

Dans chaque pli, les trois modèles utilisent les mêmes fenêtres d'entraînement et de test, les mêmes sujets de validation, la même graine et la même standardisation des canaux. La régression logistique applique aussi sa standardisation des caractéristiques ajustée uniquement sur l'entraînement. Le CNN effectue cinq époques fixes avec suivi de validation.

| Modèle | F1 macro LOSO moyen ± ET entre sujets |
|---|---:|
| logistic | 0.850 ± 0.094 |
| forest | 0.826 ± 0.100 |
| cnn | 0.900 ± 0.116 |

| Contraste apparié | Différence ± ET ; IC 95 % individuel ; p corrigée |
|---|---|
| cnn_minus_logistic | +0.050 ± 0.092 ; IC [+0.016, +0.084] ; p corrigée 0.0177 |
| cnn_minus_forest | +0.074 ± 0.108 ; IC [+0.034, +0.115] ; p corrigée 0.00232 |
| forest_minus_logistic | -0.024 ± 0.058 ; IC [-0.046, -0.003] ; p corrigée 0.0814 |

**Statut H1.2 : SUPPORTED.** Les différences comparées reposent sur les mêmes plis enregistrés, mais restent exploratoires et propres au protocole et au jeu étudiés.

## H2.1 et H2.2 — Rotation et augmentation

La campagne existante comprend 30 sujets × 3 graines × 6 stratégies × 6 angles, soit 3 240 évaluations vérifiées. Les rotations sont appliquées aux deux capteurs avant standardisation. Les comparaisons suivantes sont calculées sur les moyennes de graines par sujet, avec correction de Bonferroni séparée pour cinq angles (H2.1) et trois angles (H2.2).

| Contraste | Différence moyenne ± ET ; IC 95 % individuel ; p corrigée |
|---|---|
| Sans augmentation : 15° − 0° | -0.165 ± 0.102 ; IC [-0.203, -0.127] ; p corrigée 4.92e-09 |
| Sans augmentation : 30° − 0° | -0.254 ± 0.123 ; IC [-0.300, -0.208] ; p corrigée 1.99e-11 |
| Sans augmentation : 45° − 0° | -0.331 ± 0.141 ; IC [-0.383, -0.278] ; p corrigée 9.14e-13 |
| Sans augmentation : 90° − 0° | -0.806 ± 0.130 ; IC [-0.855, -0.757] ; p corrigée 3.56e-24 |
| Sans augmentation : 180° − 0° | -0.848 ± 0.112 ; IC [-0.890, -0.806] ; p corrigée 1.18e-26 |
| Rotation − aucune, à 0° | -0.056 ± 0.072 ; IC [-0.083, -0.029] ; p corrigée 0.00064 |
| Rotation − aucune, à 90° | +0.477 ± 0.098 ; IC [+0.440, +0.514] ; p corrigée 2.09e-21 |
| Rotation − aucune, à 180° | +0.609 ± 0.113 ; IC [+0.566, +0.651] ; p corrigée 1.05e-22 |

| Stratégie | F1 0° moyen ± ET sujets | F1 90° moyen ± ET sujets | F1 180° moyen ± ET sujets |
|---|---:|---:|---:|
| none | 0.901 ± 0.114 | 0.095 ± 0.049 | 0.053 ± 0.005 |
| noise | 0.901 ± 0.117 | 0.095 ± 0.047 | 0.053 ± 0.005 |
| scaling | 0.903 ± 0.111 | 0.098 ± 0.051 | 0.053 ± 0.005 |
| rotation | 0.845 ± 0.105 | 0.572 ± 0.095 | 0.661 ± 0.114 |
| noise_scaling | 0.902 ± 0.111 | 0.098 ± 0.052 | 0.053 ± 0.005 |
| combined | 0.842 ± 0.104 | 0.564 ± 0.097 | 0.655 ± 0.112 |

**Statuts H2.1 : SUPPORTED ; H2.2 : SUPPORTED pour les contrastes simulés examinés**, selon les intervalles individuels et la direction observée ; ces résultats restent exploratoires. La campagne n'évalue pas une poche, une main ou un sac réels.

## H3.1 — Float32 et INT8 sur les plis LOSO

Chaque CNN du nouveau protocole est évalué sur son sujet tenu à l'écart, au format Keras puis TFLite float32 et INT8. La calibration INT8 utilise au maximum 256 fenêtres tirées exclusivement du pli d'entraînement. Les scores de classification utilisent les étiquettes réelles ; l'accord est une comparaison de prédictions avec Keras.

| Format | F1 macro moyen ± ET sujets | Taille(s) (octets) | Accord moyen avec Keras |
|---|---:|---:|---:|
| float32 | 0.900 ± 0.116 | [70592] | 100.00% |
| int8 | 0.901 ± 0.115 | [27264] | 99.60% |

Contraste apparié INT8 − float32 : +0.000 ± 0.004 ; IC [-0.001, +0.002] ; p corrigée 0.649.

**Statut H3.1 : PARTIALLY SUPPORTED.** Aucun seuil de perte acceptable n'a été fixé avant les résultats ; les fichiers de modèle ne représentent pas la RAM totale d'une application.

## H3.2 — Android

Trois sessions réelles ont été réalisées sur un Xiaomi 23090RA98G sous Android 16, avec une version debug et une fenêtre synthétique constante. Chaque session comporte 50 préchauffages puis 500 appels `invoke()` ; l'application a été redémarrée entre les sessions. Les latences moyennes sont 0,1298, 0,1070 et 0,1041 ms ; les p95 sont respectivement 0,225, 0,213 et 0,223 ms. La PSS maximale échantillonnée varie de 348,28 à 359,53 MiB et le pic RSS du processus depuis son démarrage de 422,68 à 430,89 MiB. Ces mesures concernent le processus de l'application entière, pas le modèle seul ; la PSS échantillonnée peut manquer un pic bref.

**H3.2 : INCONCLUSIVE.** Aucun seuil d'acceptabilité n'a été communiqué ou documenté avant l'essai. La latence couvre seulement `invoke()` ; elle n'inclut ni prétraitement, ni transferts, ni capteurs. Ces essais sur un seul téléphone ne mesurent ni le F1 Android ni la robustesse aux placements. Les données brutes et conditions figurent dans [EMB2_benchmark_android.md](EMB2_benchmark_android.md).

## Reproduction et limites restantes

- `python -m src.fair_experiment --protocol loso --epochs 5 --output <nouveau_dossier>` ; utiliser `--resume` uniquement avec la configuration, les sources et les données d'origine.
- `python -m src.random_purged_experiment --epochs 5 --output <nouveau_dossier>`.
- `python -m src.analyze_fair --loso <dossier_loso> --random <dossier_aléatoire_purgé> --output <nouveau_dossier_analyse>`.
- Tester sur un téléphone Android autorisé, fixer les seuils de latence et de mémoire avant mesure, conserver le JSON et les conditions de l'appareil. Vérifier le prétraitement du flux mobile face à UCI-HAR et évaluer la classification avec des étiquettes indépendantes.
- Évaluer des placements physiques réels, d'autres jeux et appareils, et préenregistrer les futurs contrastes et les marges d'acceptabilité de la quantification.
