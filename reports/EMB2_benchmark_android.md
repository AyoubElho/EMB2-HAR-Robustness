# EMB-2 — Benchmark Android préliminaire

Trois sessions ont été réalisées sur **Xiaomi 23090RA98G**, Android 16 (API 36), SoC MT6886. Chaque session comprend 50 inférences de préchauffage et 500 appels `invoke()` mesurés ; l'application a été redémarrée entre les sessions. L'appareil était connecté en USB et en charge, à 85 % de batterie lors du relevé final ; le mode d'économie d'énergie était désactivé. L'état thermique détaillé et la charge des autres applications n'ont pas été suivis.

Le modèle est l'INT8 embarqué de **27 264 octets**, avec l'empreinte SHA-256 `280b1fe53c6e4af58889b2d8b996b960058960e93d496cc4dd1e3626ceb987f6` ; la bibliothèque native TFLite indique `2.20.0-dev0+selfbuilt`. L'APK est une version de débogage arm64. L'entrée est une fenêtre synthétique constante de dimensions 1 × 128 × 6. Le chronométrage couvre **uniquement `invoke()`**, sans acquisition, normalisation, quantification ni transfert des données.

| Session | Moyenne (ms) | Médiane (ms) | p95 (ms) | PSS max échantillonnée (MiB) | Pic RSS du processus (MiB) |
|---|---:|---:|---:|---:|---:|
| 1 | 0.1298 | 0.078 | 0.225 | 348.28 | 422.68 |
| 2 | 0.1070 | 0.076 | 0.213 | 359.53 | 429.86 |
| 3 | 0.1041 | 0.076 | 0.223 | 357.72 | 430.89 |

La moyenne des trois moyennes de session est **0.1136 ± 0.0141 ms** ; l'écart-type porte sur les trois sessions, pas sur trois téléphones ni sur 1 500 observations indépendantes. Les durées individuelles et 50 échantillons mémoire par session sont conservés dans les fichiers bruts du dossier `../experiments/results/android_benchmark_device_1795822637738234/`.

La PSS a été échantillonnée toutes les dix itérations, après chargement du modèle : un pic entre échantillons peut manquer. Le RSS indiqué est le maximum du **processus entier depuis son démarrage**, incluant Flutter, l'environnement d'exécution et le modèle ; ce n'est pas la mémoire du modèle seul ni un accroissement attribuable au seul modèle. Les mesures de latence portent sur une entrée synthétique fixe et une version debug ; elles ne caractérisent ni la latence de bout en bout ni tous les téléphones.

**H3.2 : INCONCLUSIVE.** Des mesures exploratoires sont désormais disponibles, mais aucun seuil numérique d'acceptabilité n'avait été communiqué ou documenté avant l'essai. Elles ne permettent donc pas de décider rétrospectivement que la latence ou la RAM est « acceptable ». Définir les seuils avant une nouvelle collecte, répéter sur une version représentative et d'autres appareils si nécessaire, et vérifier le pipeline mobile avec des données étiquetées. Le test ne mesure ni le F1 Android, ni la robustesse aux placements physiques.
