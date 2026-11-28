# Nouvelles mesures Android — 28 novembre 2026

Trois nouvelles sessions ont été effectuées sur le Xiaomi 23090RA98G sous Android 16, en version debug, avec le modèle INT8 et une entrée synthétique constante. Chaque session comprend 50 préchauffages et 500 appels `invoke()` ; l'application est redémarrée entre sessions. Les [critères exploratoires](android_seuils_20261128.md) ont été enregistrés dans le dépôt avant ces nouvelles sessions, mais après examen des anciennes mesures.

| Session | Moyenne (ms) | Médiane (ms) | p95 (ms) | PSS max échantillonnée (MiB) | Pic RSS processus (MiB) |
|---|---:|---:|---:|---:|---:|
| 1 | 0,1016 | 0,078 | 0,203 | 346,85 | 428,42 |
| 2 | 0,0913 | 0,076 | 0,157 | 365,31 | 429,80 |
| 3 | 0,0864 | 0,075 | 0,123 | 357,37 | 430,68 |

La moyenne des moyennes est de 0,0931 ± 0,0078 ms sur trois sessions. Les trois p95 sont inférieurs à l'objectif exploratoire de 128 ms et les trois maximums PSS échantillonnés sont inférieurs à 512 MiB. Ces chiffres concernent **uniquement le périmètre mesuré et cet appareil** : ils ne prouvent ni l'acceptabilité générale, ni la latence de bout en bout, ni le F1 sur des activités réelles. Le seuil de 128 ms concerne `invoke()` seul ; il ne tient pas compte de la collecte ni de la préparation des fenêtres. Le maximum PSS échantillonné peut manquer un pic bref.

Le téléphone était connecté en USB et en charge ; sa batterie était à 20 % après la première session. Les données brutes, les informations de l'appareil et les conditions relevées sont dans `experiments/results/android_benchmark_20261128_new/`. Les nouveaux critères ont été choisis après consultation des résultats précédents : les deux séries sont donc exploratoires. Le statut historique H3.2 du notebook, basé sur les anciennes sessions sans seuil préalable, demeure INCONCLUSIVE.
