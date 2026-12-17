# Script de Présentation (10 min) — EMB-2 : Robustesse Capteur HAR Embarquée

**Sujet :** Robustesse capteur de la reconnaissance d’activité humaine (HAR) embarquée  
**Cadre :** Master SDIA · S3 · IA Avancée · ENSET Mohammedia (2026–2027)  
**Auteurs :** Ayoub El Houcine, Oussama Felouach, Mbarek Ettaleby  

---

## Diapo 1 / 11 — Couverture (20 s)
- **Présentation :** Bonjour à tous. Nous présentons le projet EMB-2 sur la reconnaissance d’activité humaine sur smartphone.
- **Plan :** L’exposé dure 10 minutes et suit 6 étapes : problème, positionnement, protocole, résultats, limites et conclusion.

---

## Diapo 2 / 11 — 1. Problème et question de recherche (1 min · 0:00–1:00)
- **Le problème :**
  - Beaucoup d’articles affichent 95 à 99 % de précision parce qu’ils testent sur des données qui fuient d’un même utilisateur (split aléatoire).
  - En réalité, dès qu’un **nouvel utilisateur** tourne ou change la place de son téléphone, le modèle se trompe fortement.
- **Notre question (testable) :** Un petit CNN 1D peut-il battre les modèles classiques sur de nouveaux utilisateurs, résister aux rotations grâce à l’augmentation des données, et être compressé en INT8 sur Android sans perdre sa précision ?

---

## Diapo 3 / 11 — 2. Positionnement scientifique (1 min · 1:00–2:00)
- **3 travaux de référence :**
  - *Dehghani et al. (2019)* : montre que le split aléatoire gonfle les scores à cause des fenêtres qui se chevauchent.
  - *Um et al. (2017) / Baek et al. (2026)* : propose de tourner les signaux des capteurs pour rendre le modèle plus robuste.
  - *Anguita et al. (2013) / Jacob et al. (2018)* : base de données UCI-HAR et compression INT8 pour mobile.
- **Ce que notre étude apporte :**
  - Une comparaison **100 % juste** (mêmes 90 découpages sans fuite, même quantité de données).
  - Un test sur de **vraies positions différentes du corps** (PAMAP2) et un vrai modèle **INT8 testé sur Android**.

---

## Diapo 4 / 11 — 3. Protocole expérimental 1/2 : Données & LOSO (1 min · 2:00–3:00)
- **Données :** UCI-HAR (10 299 fenêtres de capteurs, 30 personnes, 6 activités).
- **Découpage strict (LOSO) :**
  - On entraîne sur **23 personnes**, on valide sur **6**, et on teste sur **1 personne jamais vue**.
  - On répète pour les 30 personnes × **3 graines** (`11, 22, 33`) = **90 tests**.
- **Aucune triche possible :**
  - La rotation et la normalisation sont calculées **uniquement sur les données d’entraînement**.
  - L’augmentation garde exactement le même nombre d’exemples pour comparer honnêtement.

---

## Diapo 5 / 11 — 3. Protocole expérimental 2/2 : Modèles & métriques (1 min · 3:00–4:00)
- **Modèles testés :**
  - 2 modèles classiques simples (Régression Logistique et Random Forest sur 30 statistiques).
  - 1 petit réseau **CNN 1D** sur les signaux bruts (`5` époques).
- **Ablations :** On teste 6 façons d’augmenter les données (`Aucune`, `Bruit`, `Échelle`, `Bruit+Échelle`, `Rotation`, `Combinée`) sous 6 angles (`0°` à `180°`).
- **Mesure :** Le score **F1 macro**. On fait d’abord la moyenne des 3 graines pour chaque personne, puis la moyenne sur les 30 personnes.

---

## Diapo 6 / 11 — 4. Résultats 1/3 : Baselines vs CNN 1D (1 min · 4:00–5:00)
- **H1.2 (`VALIDÉE`) :** À `0°`, sur exactement les mêmes 90 tests, le **CNN 1D (`0,900`)** bat la Régression Logistique (`0,850`, `+0,050`) et Random Forest (`0,826`, `+0,074`).
- **H1.1 (`NON CONCLUANTE`) :** Quand on nettoie le split aléatoire pour éviter la fuite temporelle, on perd ~4 200 exemples. LR et RF montent quand même (car ils reconnaissent la personne), mais le CNN baisse (`−0,042`) par manque de données. On ne peut donc pas trancher H1.1 ici.

---

## Diapo 7 / 11 — 4. Résultats 2/3 : Ablations 6 stratégies × 6 angles (1 min 15 s · 5:00–6:15)
- **H2.1 (`VALIDÉE`) :** Sans augmentation, dès qu’on tourne le capteur, le CNN s’effondre : de `0,901` (`0°`) à **`0,095` à `90°`** et **`0,053` à `180°`**.
- **H2.2 (`VALIDÉE`) :**
  - Ajouter du `Bruit` ou changer l’`Échelle` ne sert presque à rien (`F1 < 0,10` à `90°`).
  - Seule la **rotation** sauve le modèle : **`0,572` à `90°`** (`+0,477`) et **`0,661` à `180°`** (`+0,609`), avec une petite baisse de `−0,056` à `0°`.

---

## Diapo 8 / 11 — 4. Résultats 3/3 : Compression INT8 & Android (45 s · 6:15–7:00)
- **H3.1 (`VALIDÉE`) :**
  - La taille du modèle baisse de **`70,6 Ko` à `27,3 Ko` (`−61,4 %`)**.
  - Un test statistique strict (**TOST**, marge `0,01`, sur 3 nouvelles graines `44, 55, 66` et 180 plis) confirme que l’INT8 garde la **même précision** que le Float32 à `0°` (`0,905` vs `0,904`, accord `99,63 %`) et à `90°` (`0,559` vs `0,559`, accord `98,67 %`).
- **H3.2 (`NON CONCLUANTE`) :** Sur un téléphone Xiaomi Android 16, le modèle répond très vite (`~0,10 ms`), mais comme aucun objectif de vitesse/RAM n’avait été fixé avant le test et qu’on n’a testé qu’un seul téléphone, on reste prudent.

---

## Diapo 9 / 11 — 5. Analyse et limites 1/2 : Erreurs & PAMAP2 (1 min · 7:00–8:00)
- **Pourquoi le modèle échoue à `90°` :**
  - Sans rotation, la gravité change d’axe et le modèle croit presque toujours que la personne est **Allongée** (81 à 99 % des cas ; *Debout* tombe à `0,000`).
  - Avec rotation, il reconnaît bien la *Marche* (`0,75`) et la *Montée* (`0,78`), mais confond encore *Assis* (`0,24`), *Debout* et *Allongé*.
  - Grand écart entre personnes : sujet 14 (`0,56–0,61`) contre sujet 22 (`1,00`).
- **Test sur de vraies positions (PAMAP2, 8 personnes) :** Entraîné sur la poitrine (`0,69`), la rotation aide un peu au poignet (`0,32`) et à la cheville (`0,24`), mais ne suffit pas car le corps bouge différemment.

---

## Diapo 10 / 11 — 5. Analyse et limites 2/2 : Limites assumées (1 min · 8:00–9:00)
- **Nos limites :**
  - Les 90 plis partagent des sujets d’entraînement (tests statistiques exploratoires).
  - Les rotations sont simulées autour d’un seul axe (Z) à la taille.
  - L’application Android n’applique pas encore exactement les mêmes filtres qu’UCI-HAR.
  - Pas de seuil fixé à l’avance pour le benchmark Android (H3.2).
- **Ce qu’on ne peut PAS affirmer :**
  - Que le modèle marche déjà dans une poche, une main ou un sac.
  - Que H1.1 prouve la supériorité du split aléatoire (tailles de données différentes).
  - Que la précision réelle en direct sur Android est validée.

---

## Diapo 11 / 11 — 6. Conclusion (1 min · 9:00–10:00)
- **Réponse à la question :** **Oui, sous condition** — le CNN 1D marche bien sur de nouvelles personnes (`0,900`), se compresse en **INT8 (`−61,4 %`) sans perte**, et la rotation aide fortement quand le téléphone tourne (`+0,477` à `90°`), mais ne suffit pas si on change complètement d’endroit sur le corps (`PAMAP2 ≤ 0,32`).
- **Contribution :** Un projet complet, propre et reproductible (`SHA-256`, 90 plis justes, 3 240 tests d’ablation, 27 tests automatiques, prototype Android).
- **Suite du travail :** Collecter de vraies données sur smartphone (poche, main, sac, taille) avec les mêmes filtres sur Android et des seuils fixés à l’avance.