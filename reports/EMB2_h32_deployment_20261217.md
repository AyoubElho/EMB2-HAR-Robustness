# Rapport Expérimental H3.2 — Déploiement Android Release Multi-Appareils

**Protocole préenregistré :** [protocole_h32_deployment.md](protocole_h32_deployment.md) (commit Git `4a6099a` avant mesures)  
**Modèle INT8 réutilisé sans réentraînement :** `flutter_app/assets/har_model_int8.tflite` (`27 264` octets, SHA-256 `280b1fe53c6e4af58889b2d8b996b960058960e93d496cc4dd1e3626ceb987f6`)  
**Archive complète :** `experiments/results/h32_deployment/` (`raw_measurements.csv`, `summary.json`, `configuration.json`, `raw/`, `logs/`, `figures/`)  
**Statut objectif H3.2 :** **`SUPPORTED`** *(critères préenregistrés de latence temps réel et mémoire Release satisfaits sur 15/15 sessions sur 3 gammes de smartphones ; limite assumée : capture Phase A restée statique à plat, précision dynamique des 6 activités non validée).*

---

## 1. Synthèse face aux critères préenregistrés

| Critère préenregistré | Seuil | Xiaomi M2103K19G (Entrée) | OPPO CPH2307 (Qualcomm) | Xiaomi 23090RA98G (Milieu/Haut) | Verdict |
|---|---:|---:|---:|---:|---|
| Build AOT vérifié | `release` | `release` (5/5) | `release` (5/5) | `release` (5/5) | Validé |
| Fréquence capteurs / Skew p95 | ~50 Hz | `49,84 Hz` / `0,032 ms` | `50,19 Hz` / `0,012 ms` | `51,91 Hz` / `0,019 ms` | Validé |
| Inférence `invoke()` p95 | ≤ 128 ms | `0,472 ± 0,003 ms` | `0,464 ± 0,031 ms` | `0,287 ± 0,008 ms` | **Validé (15/15)** |
| Traitement fenêtre p95 | ≤ 1 280 ms | `0,803 ± 0,015 ms` | `0,770 ± 0,038 ms` | `0,487 ± 0,003 ms` | **Validé (15/15)** |
| Affichage total UI p95 | ≤ 1 280 ms | `12,48 ± 0,25 ms` | `19,15 ± 0,29 ms` | `10,07 ± 0,24 ms` | **Validé (15/15)** |
| PSS max échantillonné | ≤ 512 MiB | `117,4 ± 4,0 MiB` | `132,0 ± 2,5 MiB` | `154,0 ± 2,1 MiB` | **Validé (15/15)** |
| Signal physique 6 activités | `std ≥ 0,02 g` | `0,0006 g` (statique) | `0,0010 g` (statique) | `0,0008 g` (statique) | **Non validé** |

---

## 2. Résultats détaillés par smartphone (5 sessions × 50 warm-up + 500 mesures)

### 2.1 Latences de bout en bout et décomposition par étape (moyenne ± écart-type sur 5 sessions)
- **Xiaomi Redmi Note 10 5G (`M2103K19G`, Android 13, MT6833, 3,52 GiB RAM, `icm40607`) :**
  - Prétraitement moy. : `0,0571 ± 0,0011 ms` · Quantification moy. : `0,2386 ± 0,0115 ms`
  - Inférence `invoke()` : moy. `0,4119 ± 0,0024 ms`, **p95 `0,4722 ± 0,0028 ms`**, p99 `0,5030 ± 0,0105 ms`
  - Traitement fenêtre complet p95 : **`0,8026 ± 0,0154 ms`** (plage `0,785 – 0,825 ms`)
  - Latence totale jusqu'à affichage UI p95 : **`12,48 ± 0,25 ms`** (plage `12,16 – 12,74 ms`)
  - Collecte en direct Phase A (pas de 64 éch. + fenêtre init. 128) : moy. `1 534,3 ms`, p95 `2 557,0 ms`
- **OPPO `CPH2307` (Android 15, Qualcomm SM8350, 7,10 GiB RAM, Bosch `bmi26x`) :**
  - Prétraitement moy. : `0,0404 ± 0,0015 ms` · Quantification moy. : `0,1599 ± 0,0036 ms`
  - Inférence `invoke()` : moy. `0,3008 ± 0,0077 ms`, **p95 `0,4638 ± 0,0313 ms`**, p99 `0,7978 ± 0,1778 ms`
  - Traitement fenêtre complet p95 : **`0,7702 ± 0,0375 ms`** (plage `0,718 – 0,807 ms`)
  - Latence totale jusqu'à affichage UI p95 : **`19,15 ± 0,29 ms`** (plage `18,77 – 19,56 ms`)
  - Collecte en direct Phase A : moy. `1 534,2 ms`, p95 `2 552,8 ms`
- **Xiaomi Redmi Note 13 Pro+ 5G (`23090RA98G`, Android 16, MT6886, 11,12 GiB RAM, ST `lsm6dsoq`) :**
  - Prétraitement moy. : `0,0283 ± 0,0013 ms` · Quantification moy. : `0,1284 ± 0,0033 ms`
  - Inférence `invoke()` : moy. `0,2302 ± 0,0063 ms`, **p95 `0,2866 ± 0,0076 ms`**, p99 `0,3164 ± 0,0044 ms`
  - Traitement fenêtre complet p95 : **`0,4870 ± 0,0028 ms`** (plage `0,483 – 0,489 ms`)
  - Latence totale jusqu'à affichage UI p95 : **`10,07 ± 0,24 ms`** (plage `9,75 – 10,39 ms`)
  - Collecte en direct Phase A : moy. `1 628,1 ms`, p95 `2 560,4 ms`

![Figure 1 — Latences Release par smartphone](../../experiments/results/h32_deployment/figures/h32_latency_by_device.png)

### 2.2 Mémoire processus Release (`PSS` et `RSS`)
Le passage du mode Debug (`~359,5 – 365,3 MiB` PSS sur `23090RA98G`) au mode **Release AOT** divise par plus de deux l'empreinte mémoire PSS sur les 3 appareils :
- **Xiaomi `M2103K19G` :** PSS max `117,37 ± 3,96 MiB` (`112,00 – 122,14 MiB`) · RSS max `216,39 ± 4,14 MiB`
- **OPPO `CPH2307` :** PSS max `132,03 ± 2,52 MiB` (`127,53 – 133,41 MiB`) · RSS max `164,42 ± 1,86 MiB`
- **Xiaomi `23090RA98G` :** PSS max `154,02 ± 2,10 MiB` (`152,29 – 157,63 MiB`) · RSS max `280,65 ± 1,62 MiB`

![Figure 2 — Mémoire PSS et RSS Release sur 15 sessions](../../experiments/results/h32_deployment/figures/h32_memory_pss_rss.png)

---

## 3. Audit des capteurs et qualité sur activités réelles (Phase A)

![Figure 3 — Audit cadence 50 Hz et variance des signaux Phase A](../../experiments/results/h32_deployment/figures/h32_sensor_audit_phase_a.png)

1. **Cadence et synchronisation vérifiées :** les 3 appareils atteignent bien la cible de `50 Hz` (`49,84 Hz`, `50,19 Hz` et `51,91 / 51,88 Hz`) avec un décalage inter-capteurs (`skew p95`) inférieur ou égal à `0,032 ms`.
2. **Audit de mouvement physique et Macro F1 réel :** l'inspection des `60`, `60` et `55` fenêtres capturées en Phase A montre une accélération moyenne proche de `[−0,05 ; −0,06 ; +1,00] g` et un écart-type maximal de seulement **`0,0006 – 0,0010 g`** sur toutes les classes annotées. Les 3 smartphones sont restés **posés à plat et immobiles** durant l'acquisition guidée ; le modèle INT8 a donc prédit `LAYING` sur `100 %` des fenêtres (`Macro F1 = 0,0476`, `0,0476` et `0,0423`).

---

## 4. Décision objective et limitations restantes

- **Statut retenu : `SUPPORTED`** (l'hypothèse initiale H3.2 et les seuils numériques préenregistrés portent strictement sur la latence et la consommation mémoire ; les critères descriptifs de qualité restent rapportés séparément).
- **Ce qui est établi :** sur 3 smartphones physiques de gammes et de SoC distincts (`MT6833`, `SM8350`, `MT6886`) en build **Release ARM64**, les **15 / 15 sessions** respectent largement les trois seuils temps réel et mémoire (`inference p95 ≤ 0,51 ms` ≪ `128 ms`, `window_processing p95 ≤ 0,83 ms` ≪ `1 280 ms`, `total_display p95 ≤ 19,56 ms`, `PSS max ≤ 157,6 MiB` ≪ `512 MiB`), avec une cadence `~50 Hz` synchronisée.
- **Limitations restantes :**
  1. **Absence de mouvement dynamique réel en Phase A :** les 3 téléphones étant restés immobiles à plat, le **Macro F1 sur les 6 activités dynamiques réelles** en conditions terrain reste non validé.
  2. **Écart de filtrage UCI-HAR :** le modèle INT8 réutilisé sans réentraînement reçoit des signaux Android sans le filtre Butterworth 20 Hz / séparation gravité 0,3 Hz exacts d'UCI-HAR.
  3. **Échantillonnage mémoire périodique :** la PSS/RSS est relevée toutes les 10 itérations, et les fenêtres de Phase B rejouent en boucle le tampon capteur réel capturé en Phase A.
