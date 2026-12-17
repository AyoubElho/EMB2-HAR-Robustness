# Protocole Préenregistré — Campagne H1.1 à Budget Égal et Fenêtres de Test Identiques

**Date de préenregistrement :** 2026-12-17 (figé et commité sous Git *avant* l'implémentation finale et toute exécution de la campagne H1.1)  
**Hypothèse testée :** **H1.1** — *À budget d'entraînement égal, distribution de classes identique, suppression stricte des chevauchements temporels et fenêtres de test strictement identiques, le split aléatoire intra-sujet obtient un F1 macro supérieur au protocole LOSO.*  
**Dossier d'archivage :** `experiments/results/h11_matched_20261217/` (toutes les anciennes expériences `fair_analysis_v1`, `fair_loso_quantization_v1`, etc. sont conservées intactes).

---

## 1. Élimination des chevauchements et appariement strict

1. **Base sans chevauchement (`even_idx`) :** sélection des fenêtres d'indice pair dans UCI-HAR (`5 150` fenêtres sur `10 299`), vérifiée par `overlap_edges(data.x, data.subjects)` comme contenant **0 arête de chevauchement ou d'adjacence** (`≥ 18` fenêtres par couple `(sujet, classe)` pour les `30` sujets × `6` classes).
2. **Graines inédites :** **`[77, 88, 99]`** (distinctes des graines historiques `11, 22, 33` et des graines H3.1 `44, 55, 66`).
3. **Pour chaque pli `(sujet s ∈ {1..30}, graine k ∈ {77, 88, 99})` (`90` plis appariés) :**
   - **Jeu de test strictement identique $T_{s,k}$ :** `33 %` des fenêtres non chevauchantes du sujet $s$, tirées de façon stratifiée sur les 6 classes (`≥ 6` fenêtres par classe). **LOSO** et **Random** sont évalués exactement sur le même $T_{s,k}$.
   - **Pool LOSO :** `23` sujets d'entraînement / `6` sujets de validation issus de `subject_split(data.subjects, s, k)` filtrés sur `even_idx` (le sujet $s$ est **totalement exclu** de Train et Val).
   - **Pool Random :** toutes les fenêtres de `even_idx` hors $T_{s,k}$ (incluant donc les `67 %` restantes du sujet $s$ ainsi que les `29` autres sujets), découpées de manière stratifiée entre Train et Validation dans la même proportion que le LOSO.
   - **Contrôle exact du budget et de la distribution des classes :** pour chaque classe $c \in \{0..5\}$, on calcule :
     $$n_{\text{train}, c} = \min(\text{count}_{\text{LOSO-train}}(c),\, \text{count}_{\text{Random-train}}(c)), \quad n_{\text{val}, c} = \min(\text{count}_{\text{LOSO-val}}(c),\, \text{count}_{\text{Random-val}}(c))$$
     et l'on échantillonne sans remise exactement $n_{\text{train}, c}$ et $n_{\text{val}, c}$ fenêtres dans chaque protocole. Ainsi, **LOSO** et **Random** reçoivent exactement le même nombre total d'exemples d'entraînement, le même nombre d'exemples de validation, et exactement la même distribution des 6 classes.

---

## 2. Modèles, hyperparamètres et prétraitement

- **Modèles comparés :**
  1. **Régression logistique (`logistic`)** via `make_baseline('logistic', seed)` sur les 30 variables statistiques (`extract_features`).
  2. **Random Forest (`forest`)** via `make_baseline('forest', seed)` sur les 30 variables statistiques (`extract_features`).
  3. **CNN 1D (`cnn`)** via `train_cnn(..., epochs=5, batch_size=128, fixed_epochs=True)` sur signaux `128 × 6`.
- **Standardisation sans fuite :** `ChannelStandardizer.fit(x_train)` ajusté séparément sur les fenêtres d'entraînement de chaque bras (`LOSO` vs `Random`), puis appliqué aux fenêtres de validation et au test commun $T_{s,k}$.

---

## 3. Méthode statistique et règles de décision fixées *a priori*

- **Unité d'inférence :** $n = 30$ sujets (moyenne des 3 graines `77, 88, 99` par sujet, $df = 29$).
- **Contraste apparié par modèle $m$ :** $d_{s,m} = \text{F1}_{\text{Random}, s, m} - \text{F1}_{\text{LOSO}, s, m}$.
- **Statistiques calculées :** moyenne $\bar{d}_m$, écart-type $s_{d,m}$, **intervalle de confiance à 95 % bilatéral**, $p$-value bilatérale du test $t$ apparié, et **$p$-value corrigée par Bonferroni** sur la famille des 3 modèles ($p_{\text{Bonf}, m} = \min(1,\, 3\, p_m)$).

### Classification par modèle $m$
- **Positif significatif :** $\bar{d}_m > 0$, borne inférieure de l'IC 95 % $> 0$ et $p_{\text{Bonf}, m} < 0{,}05$.
- **Négatif significatif :** $\bar{d}_m < 0$, borne supérieure de l'IC 95 % $< 0$ et $p_{\text{Bonf}, m} < 0{,}05$.
- **Non significatif :** $p_{\text{Bonf}, m} \ge 0{,}05$ ou IC 95 % contenant $0$. *(Règle stricte : une absence de différence significative n'est **jamais** interprétée comme une preuve d'équivalence.)*

### Règle de décision globale pour H1.1
- **`SUPPORTED`** : les **3 modèles** (`logistic`, `forest`, `cnn`) sont **positifs significatifs**.
- **`NOT SUPPORTED`** : aucun modèle n'est positif significatif (tous négatifs significatifs et/ou non significatifs, sans jamais assimiler non-significativité et équivalence).
- **`PARTIALLY SUPPORTED`** : résultats **contradictoires ou dépendants du modèle** (par ex. `logistic` et/ou `forest` positifs significatifs tandis que `cnn` est non significatif ou négatif significatif, ou mélange de signes significatifs opposés).
