# Protocole Expérimental Préenregistré — Campagne H3.2 (Déploiement Android Release Multi-Appareils)

**Date de préenregistrement :** 2026-12-17 (figé et versionné sous Git *avant* la compilation Release modifiée et toute mesure expérimentale)  
**Hypothèse évaluée :** **H3.2** — *Le modèle INT8 déployé en application Flutter Release atteint une latence d'inférence et de traitement temps réel acceptables ainsi qu'une consommation mémoire maîtrisée sur des smartphones Android physiques de gammes distinctes, avec des signaux capteurs réels couvrant les 6 activités étudiées.*  
**Dossier d'archivage cible :** `experiments/results/h32_deployment/`

---

## 1. Analyse de l'existant et réutilisation du modèle

### 1.1 Artefacts réutilisés sans réentraînement
- **Modèle INT8 TFLite existant :** `flutter_app/assets/har_model_int8.tflite` (`27 264` octets, empreinte SHA-256 `280b1fe53c6e4af58889b2d8b996b960058960e93d496cc4dd1e3626ceb987f6`), issu de l'exportation quantifiée `OpsSet.TFLITE_BUILTINS_INT8` (entrées/sorties `int8`, dimensions `1 × 128 × 6` $\to$ `1 × 6`). Aucun réentraînement ni recalibration n'est effectué.
- **Configuration de prétraitement et classes :** `flutter_app/assets/preprocessing_config.json` (`mean` et `scale` à 6 canaux : `total_acc_{x,y,z}` en $g$ et `body_gyro_{x,y,z}` en $\text{rad/s}$, `sampling_hz: 50`, `window_size: 128`) et `flutter_app/assets/labels.json` (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`).
- **Archives conservées intactes :** `experiments/results/android_benchmark_device_1795822637738234/` et `experiments/results/android_benchmark_20261128_new/` restent inchangées.

### 1.2 Limitations identifiées sur le benchmark H3.2 historique (`INCONCLUSIVE`)
1. **Build Debug uniquement :** les séries antérieures utilisaient un APK Debug ARM64, non représentatif du code machine AOT et de l'empreinte RAM d'une application Release.
2. **Seuils non préenregistrés :** la Série 1 n'avait aucun seuil ; la Série 2 a posé `128 ms` / `512 MiB` *après* lecture de la Série 1.
3. **Un seul appareil testé :** uniquement `Xiaomi 23090RA98G` (Android 16, MT6886, 12 Go RAM).
4. **Entrée synthétique et chronométrage partiel :** seul `interpreter.invoke()` était mesuré sur une fenêtre constante nulle, sans capture capteur, prétraitement (`normalizeWindow`), quantification (`quantizeInt8`), déquantification (`dequantizeInt8`) ni rafraîchissement de l'interface.
5. **Absence d'audit de cadence/synchronisation capteurs :** le code `main_native.dart` échantillonnait par `Timer.periodic(20 ms)` sans mesurer la fréquence réelle obtenue, la gigue ni l'écart temporel accéléromètre/gyroscope.
6. **Écart de filtrage capteur connu :** l'application Flutter n'applique pas le filtrage médian / Butterworth 20 Hz / séparation gravité 0,3 Hz d'UCI-HAR (limitation matérielle/algorithmique assumée tant que le modèle n'est pas réentraîné sur signaux Android bruts).
7. **Absence de protocole complet sur 6 activités réelles :** aucun Macro F1 n'a été mesuré sur 5 sessions multi-appareils avec capture réelle annotée des 6 classes.

---

## 2. Appareils physiques de la campagne (3 gammes, aucun émulateur)

| Identifiant | Fabricant & Modèle | Gamme | SoC | RAM totale | Android (API) | Capteurs IMU matériels |
|---|---|---|---|---:|---|---|
| `89ijcqjbkrugdm5h` | Xiaomi Redmi Note 10 5G (`M2103K19G`) | Entrée de gamme | MediaTek MT6833 | ~3,52 GiB | Android 13 (API 33) | `icm40607_acc` + `icm40607_gyro` |
| `H6SGLB4P49IJHMAM` | Xiaomi Redmi Note 13 Pro+ 5G (`23090RA98G`) | Milieu/Haut de gamme | MediaTek MT6886 | ~11,12 GiB | Android 16 (API 36) | `lsm6dsoq_acc` + `lsm6dsoq_gyro` |
| `44384daf` | OPPO `CPH2307` | Haut de gamme Qualcomm | Qualcomm SM8350 | ~7,10 GiB | Android 15 (API 35) | Bosch `bmi26x` Acc + Gyro |

---

## 3. Critères d'acceptation prédéfinis et justifiés

| Critère | Seuil préenregistré (par session) | Justification scientifique et temps réel |
|---|---|---|
| **Latence d'inférence TFLite (`inference_ms`) p95** | **≤ 128 ms** | À 50 Hz, une fenêtre de 128 pas avec 50 % de recouvrement (`stride = 64`) produit une nouvelle prédiction toutes les `64 / 50 = 1 280 ms`. Limiter `invoke()` à ≤ 10 % de cette période (`128 ms`) garantit une large marge CPU pour les autres tâches. |
| **Latence de traitement complet d'une fenêtre (`window_processing_ms`) p95** | **≤ 1 280 ms** | Couvre normalisation (`normalizeWindow`), quantification (`quantizeInt8`), `invoke()`, déquantification (`dequantizeInt8`) et sélection de classe (`argmax`). Pour traiter en temps réel à 50 Hz / overlap 50 % sans accumulation de retard, `p95 ≤ 1 280 ms` est une condition physique nécessaire. |
| **Consommation mémoire maximale échantillonnée PSS** | **≤ 512 MiB** | Enveloppe processus réaliste (Flutter AOT + moteur TFLite + modèle) compatible avec des appareils Android grand public dès ~3,5–4 GiB de RAM (`M2103K19G`) sans pression mémoire critique. |

**Métriques complémentaires relevées (sans seuil post-hoc caché) :**
- **Collecte des signaux (`signal_collection_ms`) :** en capture réelle en direct, temps mur pour accumuler `64` échantillons synchronisés à `50 Hz` (`~1 280 ms` nominal) + fréquence effective mesurée (Hz) et décalage accéléromètre/gyroscope (`|t_acc - t_gyro|`). En rejeu de benchmark sur fenêtres réelles, temps d'extraction/lecture de la fenêtre depuis le tampon capteur réel.
- **Temps de prétraitement (`preprocessing_ms`)** et **temps de quantification (`quantization_ms`)**.
- **Latence totale jusqu'à l'affichage (`total_display_latency_ms`) :** du début du traitement de la fenêtre jusqu'au callback de rendu de trame Flutter (`WidgetsBinding.instance.addPostFrameCallback`) après `setState`.
- **Mémoire RSS (`VmRSS` et pic `VmHWM`)** et **PSS (`Debug.MemoryInfo.totalPss`)** : échantillonnés avant warm-up, toutes les 10 itérations, et en fin de session.
- **Indicateurs statistiques :** moyenne, médiane, écart-type, p95, p99 et maximum par session, puis synthèse par smartphone.
- **Qualité prédictive sur signaux réels annotés (`Macro F1`, exactitude, matrice de confusion) :** évaluée sur les **6 activités humaines réelles** collectées sur chaque smartphone physique, rapportée de manière descriptive et transparente (en distinguant la performance technique temps réel de la capacité de généralisation du modèle UCI-HAR face aux capteurs Android non filtrés).

---

## 4. Plan expérimental

1. **Build Release et tests unitaires :** compilation `flutter build apk --release` (AOT arm64), exécution de `flutter test`, installation sur les 3 smartphones physiques, vérification de l'empreinte SHA-256 du modèle INT8 embarqué.
2. **Phase A — Capture capteurs réels annotés (6 activités × 3 smartphones) :**
   - Chaque smartphone enregistre des séquences réelles annotées pour les **6 activités** (`LAYING`, `SITTING`, `STANDING`, `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`) à `50 Hz` demandé, en fenêtres de `128` instants avec `50 %` d'overlap (`stride = 64`), en excluant les transitions.
   - Relevé de la fréquence effective accéléromètre/gyroscope, de la synchronisation temporelle, de `signal_collection_ms`, du pipeline complet et du **Macro F1** sur les fenêtres réelles annotées.
3. **Phase B — Benchmark instrumenté (5 sessions × 3 smartphones = 15 sessions) :**
   - Entre chaque session, arrêt complet et redémarrage du processus applicatif (`am force-stop` puis lancement).
   - Chaque session exécute **50 appels de préchauffage (`warm-up`)** suivis de **500 itérations mesurées** alimentées par les **véritables fenêtres capteurs réelles des 6 activités** enregistrées sur ce même smartphone.
   - Relevé du niveau de batterie, de l'état de charge USB et de la température batterie au début et à la fin de chaque session.

---

## 5. Règles de décision pour H3.2

- **`SUPPORTED` :** les 3 smartphones physiques produisent chacun 5 sessions Release valides (`15 / 15` sessions) avec signaux capteurs réels des 6 activités ; fréquence 50 Hz et synchronisation vérifiées ; **100 % des 15 sessions** respectent simultanément `p95(inference_ms) ≤ 128 ms`, `p95(window_processing_ms) ≤ 1 280 ms` et `max_sampled_PSS ≤ 512 MiB` ; et la latence d'affichage ainsi que le Macro F1 réel sur les 6 activités sont mesurés et documentés avec leurs limites.
- **`PARTIALLY SUPPORTED` :** les seuils sont satisfaits sur certains appareils/sessions mais pas sur tous (par ex. dépassement sur le téléphone d'entrée de gamme MT6833), ou `inference_ms` passe mais `window_processing_ms` / `total_display_latency_ms` dépasse `1 280 ms`.
- **`NOT SUPPORTED` :** dépassement systématique d'un ou plusieurs seuils prédéfinis sur les appareils testés.
- **`INCONCLUSIVE` :** campagne incomplète (< 3 appareils, < 5 sessions valides/appareil ou échec bloquant d'acquisition des 6 activités réelles).
