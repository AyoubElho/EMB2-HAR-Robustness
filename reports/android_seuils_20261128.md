# Critères exploratoires pour de nouvelles mesures Android

Fixés le 28 novembre 2026 avant les nouvelles sessions sur le téléphone Xiaomi 23090RA98G. Les trois sessions antérieures avaient déjà été examinées : ces critères sont donc **choisis après connaissance des résultats précédents** et ne constituent pas un préenregistrement indépendant de l'étude initiale.

| Critère | Objectif exploratoire par session | Périmètre |
|---|---:|---|
| Latence p95 | ≤ 128 ms | Uniquement l'appel TFLite `invoke()`, sur l'entrée synthétique du benchmark existant. |
| Mémoire PSS | ≤ 512 MiB | Maximum échantillonné du processus entier après chargement du modèle, toutes les 10 itérations. |

À 50 Hz, le pas de 64 échantillons correspond à 1 280 ms entre deux prédictions ; 128 ms représente 10 % de cet intervalle pour le seul appel d'inférence. La limite de 512 MiB est un budget provisoire pour le processus, choisi pour cette expérience et non une exigence du cours ou une limite universelle. Ni l'un ni l'autre ne garantit une expérience utilisateur satisfaisante.

Protocole : modèle INT8 et application debug existants ; trois sessions après redémarrage de l'application, chacune avec 50 préchauffages et 500 appels, fichiers bruts et conditions de l'appareil conservés. Comparer chaque session aux deux objectifs, sans modifier les seuils selon les nouveaux résultats. La PSS est échantillonnée et peut manquer un pic ; elle comprend Flutter et l'environnement, pas seulement le modèle.

Les mesures ne couvrent pas la lecture des capteurs, la normalisation, les transferts ou la qualité de classification. Elles ne démontrent ni la latence de bout en bout ni la robustesse de placement, et concernent un seul téléphone. Les anciennes sessions restent descriptives et leur statut initial ne change pas.
