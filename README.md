## Explication complète des résultats du notebook

Ce document présente les données, les protocoles expérimentaux, les modèles, les résultats des trois questions de recherche (QR1, QR2, QR3), les six hypothèses et les limites scientifiques.

Il accompagne [le notebook principal](notebooks/00_EMB2_Projet_Complet.ipynb), qui lit et vérifie les résultats archivés sans réentraîner les modèles.

> **Note méthodologique :** les statuts et les valeurs ci-dessous reprennent les résultats archivés disponibles. Les analyses statistiques sont exploratoires ; elles ne constituent pas une preuve confirmatoire indépendante. Si des fichiers requis manquent, le notebook peut afficher un autre statut, notamment NOT TESTED.

## Organisation du projet

| Emplacement | Contenu |
|---|---|
| [notebooks/](notebooks/) | Notebook principal : analyse des résultats et figures. |
| [src/](src/) | Code Python : préparation des données, modèles, expériences et évaluation. |
| [data/](data/) | Informations sur les données UCI-HAR et emplacement facultatif des données locales. |
| [experiments/results/](experiments/results/) | Résultats et configurations des campagnes expérimentales. |
| [experiments/logs/](experiments/logs/) | Journaux des expériences. |
| [artifacts/](artifacts/) | Modèles exportés et fichiers associés. |
| [reports/](reports/) | Rapports, protocoles et figures ; certains rapports décrivent un état historique. |
| [flutter_app/](flutter_app/) | Prototype Flutter et benchmark Android. |
| [tests/](tests/) | Tests du code et du notebook. |
| [run_pipeline.sh](run_pipeline.sh) | Lancement d'une nouvelle campagne ; cette opération peut être longue. |
| [reproduce_results.sh](reproduce_results.sh) | Relance des campagnes principales à cinq époques dans un nouveau dossier. |
| [prompt](prompt) | Notes de préparation de l'article. |

Le notebook lit notamment `src/`, `experiments/results/`, `artifacts/` et `reports/` : ces dossiers doivent rester disponibles pour reproduire l'analyse.

### Relancer les expériences principales

Depuis la racine, après installation de [requirements.txt](requirements.txt) et téléchargement du jeu UCI-HAR, exécuter :

```bash
./reproduce_results.sh experiments/results/nouvelle_reproduction
```

Le dossier de sortie doit être **nouveau**. En option, donner le chemin du dossier `UCI HAR Dataset` comme deuxième argument ; le chemin par défaut est `../UCI HAR Dataset`. Activer au préalable l'environnement Python voulu ou définir `EMB2_PYTHON` avec le chemin de son interpréteur. Les dépendances complètes de l'environnement historique sont dans [requirements-lock.txt](requirements-lock.txt) ; Jupyter doit être installé pour exécuter le notebook.

Cette commande relance la campagne des rotations, la comparaison LOSO appariée et la séparation aléatoire purgée avec les graines 11, 22 et 33 et cinq époques, puis calcule les résumés. Elle peut demander de nombreuses heures et beaucoup d'espace disque. Les sources et versions installées sont copiées dans le nouveau dossier. En cas d'interruption, les fichiers produits sont conservés ; la commande ne reprend pas automatiquement, afin d'éviter d'écraser les résultats.

Le notebook principal lit toujours les résultats archivés aux chemins qu'il indique. Cette commande ne les remplace pas, ne refait pas le benchmark Android et ne garantit pas que chaque valeur numérique sera exactement identique. Les anciennes campagnes n'ont pas toutes les preuves de provenance nécessaires pour établir rétroactivement un protocole figé avant les résultats.

Les [nouvelles mesures Android du 28 novembre](reports/EMB2_android_nouvelles_mesures_20261128.md) sont une expérience séparée du benchmark historique présenté ci-dessous. Elles utilisent des critères exploratoires documentés avant ces nouvelles sessions, mais après consultation des résultats précédents.

Une [étude complémentaire des positions corporelles](reports/EMB2_positions_pamap2_20261128.md) utilise le jeu public [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) et le [protocole fixé pour cette étude](reports/protocole_positions_pamap2.md). Elle compare huit sujets et trois graines : pour le CNN, l'augmentation par rotation fait passer le F1 moyen de 0,204 à 0,319 au poignet et de 0,102 à 0,236 à la cheville, contre 0,657 à 0,612 sur la poitrine. Télécharger l'archive officielle (environ 656 Mo) et extraire le dossier `Protocol` de l'archive interne sous `data/raw/PAMAP2_Dataset/Protocol`. Pour lancer une nouvelle campagne dans un dossier inexistant :

```bash
python -m src.evaluate_pamap2_positions \
  --data data/raw/PAMAP2_Dataset/Protocol \
  --output experiments/results/nouvelles_positions
```

La campagne entraîne les modèles sur la poitrine puis teste les trois capteurs pour chaque sujet réservé ; elle peut prendre plusieurs minutes. Après interruption, ajouter `--resume` avec les mêmes chemins : la reprise vérifie les empreintes des données, du code et du protocole. Les IMU PAMAP2 ne sont pas des smartphones ; cette étude ne prouve pas la robustesse d'un téléphone en poche.

---

# 1. Présentation générale du projet

Le projet étudie la reconnaissance des activités humaines (*Human Activity Recognition*, HAR) à partir des capteurs inertiels d'un smartphone.

Les trois questions de recherche sont :

| Question | Objectif |
|---|---|
| QR1 | Le modèle peut-il reconnaître les activités de personnes inconnues ? |
| QR2 | Le modèle reste-t-il performant lorsque l'orientation du smartphone change ? |
| QR3 | Peut-on déployer le modèle sur un smartphone avec une taille, une latence et une consommation mémoire raisonnables ? |

Les modèles comparés sont la régression logistique, Random Forest et un CNN 1D. Le projet étudie également LOSO, l'augmentation de données par rotation, la quantification Float32 vers INT8, TensorFlow Lite et l'intégration Android/Flutter.

# 2. Dataset et exploration des données

L'étude principale utilise le dataset **UCI Human Activity Recognition Using Smartphones**. Une étude complémentaire, décrite en section 6.6 bis, utilise PAMAP2 avec des capteurs corporels à différentes positions.

## 2.1 Composition du dataset

| Caractéristique | Valeur |
|---|---:|
| Nombre de personnes | 30 |
| Nombre d'activités | 6 |
| Nombre de fenêtres | 10 299 |
| Échantillons par fenêtre | 128 |
| Nombre de canaux | 6 |
| Fréquence d'échantillonnage | 50 Hz |
| Durée d'une fenêtre | 2,56 secondes |
| Chevauchement | 50 % |

Les six activités sont :

| Label | Activité |
|---|---|
| 1 | WALKING — marcher |
| 2 | WALKING_UPSTAIRS — monter les escaliers |
| 3 | WALKING_DOWNSTAIRS — descendre les escaliers |
| 4 | SITTING — être assis |
| 5 | STANDING — être debout |
| 6 | LAYING — être allongé |

## 2.2 Les six canaux

Le dataset contient trois canaux d'accéléromètre et trois canaux de gyroscope :

| Capteur | Canal | Information |
|---|---|---|
| Accéléromètre | `total_acc_x` | Accélération selon X |
| Accéléromètre | `total_acc_y` | Accélération selon Y |
| Accéléromètre | `total_acc_z` | Accélération selon Z |
| Gyroscope | `body_gyro_x` | Rotation autour de X |
| Gyroscope | `body_gyro_y` | Rotation autour de Y |
| Gyroscope | `body_gyro_z` | Rotation autour de Z |

La forme des données observée dans le notebook est :

```text
(10299, 128, 6)
```

Cela signifie 10 299 fenêtres, 128 instants par fenêtre et 6 canaux à chaque instant.

À 50 Hz, une fenêtre représente :

$$
\frac{128}{50}=2.56\ \text{secondes}
$$

Les fenêtres se chevauchent à 50 %. Deux fenêtres successives partagent donc la moitié de leurs échantillons. Elles ne sont pas indépendantes.

Le notebook indique également que les signaux ne contiennent aucune valeur manquante.

![Nombre de fenêtres UCI-HAR pour chacune des six activités](reports/figures_readme/uci-har-activites.png)

![Accélération et vitesse angulaire sur les trois axes pour une fenêtre de marche](reports/figures_readme/uci-har-signaux.png)

# 3. Prétraitement et protocole expérimental

## 3.1 Validation LOSO

LOSO signifie *Leave-One-Subject-Out*. Une personne entière est réservée pour le test. Les effectifs ci-dessous concernent la campagne UCI-HAR ; l'étude PAMAP2 utilise huit sujets admissibles et ses propres répartitions par pli.

Pour un pli donné :

- 23 sujets sont utilisés pour l'entraînement ;
- 6 sujets sont utilisés pour la validation ;
- 1 sujet est utilisé pour le test.

Pour chaque graine, le processus est répété afin que chacun des 30 sujets soit réservé au test une fois.

Le notebook utilise trois graines :

$$
Seeds=\{11,22,33\}
$$

La nouvelle campagne LOSO appariée comprend donc 30 sujets × 3 graines, soit 90 plis archivés. Les campagnes historiques n'ont pas conservé les listes exactes de sujets par pli ni les empreintes du code ; le notebook ne peut pas vérifier indépendamment leurs séparations d'origine.

Un exemple observé dans le notebook donne 347 fenêtres de test pour le sujet concerné.

## 3.2 Standardisation

Les canaux sont standardisés avec :

$$
X_{norm}=\frac{X-\mu}{\sigma}
$$

où $X$ est la valeur originale, $\mu$ la moyenne et $\sigma$ l'écart-type.

Les moyennes et écarts-types sont calculés uniquement sur les données d'entraînement afin d'éviter une fuite d'information depuis les données de test.

## 3.3 Métrique : F1 Macro

Pour une classe :

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

Le F1 Macro est la moyenne des F1 des six classes :

$$
F1_{\mathrm{macro}} = \frac{1}{6} \sum_{i=1}^{6} F1_i
$$

Chaque activité contribue donc de manière égale au score final.

# 4. Modèles comparés

## 4.1 Régression logistique

La régression logistique utilise 30 caractéristiques statistiques calculées à partir des six canaux. Pour chaque canal, le notebook calcule :

1. moyenne ;
2. écart-type ;
3. minimum ;
4. maximum ;
5. RMS (*Root Mean Square*).

Cela donne :

$$
6\times5=30\ \text{caractéristiques}
$$

## 4.2 Random Forest

Random Forest combine plusieurs arbres de décision. Le notebook utilise 100 arbres et les mêmes 30 caractéristiques statistiques.

## 4.3 CNN 1D

Le CNN 1D reçoit directement une fenêtre de forme :

$$
Input=(128,6)
$$

L'architecture comprend notamment :

- Conv1D avec 32 filtres et noyau 7 ;
- Batch Normalization et ReLU ;
- MaxPooling ;
- Conv1D avec 64 filtres et noyau 5 ;
- Batch Normalization et ReLU ;
- MaxPooling ;
- Global Average Pooling ;
- Dense de 64 neurones ;
- Dropout de 0,25 ;
- Softmax de 6 classes.

Le CNN apprend des motifs temporels directement à partir des signaux, contrairement aux modèles classiques qui utilisent les caractéristiques statistiques résumées.

![Perte d’entraînement et de validation sur cinq époques pour le CNN avec rotation, sujet 1 et graine 11](reports/figures_readme/cnn-apprentissage.png)

*Exemple d’apprentissage pour un seul pli avec augmentation par rotation.*

---

# 5. QR1 — Généralisation à des sujets inconnus

QR1 étudie deux hypothèses, dans l'ordre H1.1 puis H1.2.

Le notebook commence aussi par un tableau historique sans augmentation et à 0° : régression logistique **0.850 ± 0.094**, Random Forest **0.826 ± 0.100** et CNN **0.901 ± 0.114**. Les baselines et le CNN proviennent de campagnes distinctes : ces chiffres sont descriptifs. Les résultats de H1.2 ci-dessous proviennent de la nouvelle comparaison à plis identiques, où le CNN obtient **0.900 ± 0.116**.

## 5.1 H1.1 — LOSO vs séparation aléatoire

**Hypothèse H1.1 :** la performance obtenue avec une évaluation LOSO indépendante des sujets est inférieure à celle obtenue avec une séparation aléatoire entraînement/test.

### A. Comprendre les protocoles

**Random Split :** les fenêtres sont réparties aléatoirement entre entraînement, validation et test. Une même personne peut apparaître dans plusieurs ensembles.

**LOSO :** une personne entière est réservée pour le test. Le modèle ne voit pas cette personne pendant l'entraînement.

LOSO est intéressant pour mesurer la généralisation à une nouvelle personne. Le Random Split peut mesurer une situation différente, puisque des données d'une même personne peuvent être présentes dans l'entraînement et le test.

### B. Résultats

| Modèle | LOSO : F1 Macro moyen ± ET sujets | Aléatoire purgé : F1 Macro moyen ± ET sujets |
|---|---:|---:|
| Régression logistique | 0.850 ± 0.094 | 0.894 ± 0.063 |
| Random Forest | 0.826 ± 0.100 | 0.917 ± 0.047 |
| CNN 1D | 0.900 ± 0.116 | 0.859 ± 0.085 |

![F1 macro moyen et écart-type entre sujets pour les trois modèles en LOSO et en séparation aléatoire purgée](reports/figures_readme/loso-vs-aleatoire.png)

La séparation aléatoire purgée exclut des fenêtres afin de limiter les chevauchements et les fuites entre partitions. Le notebook indique toutefois que les deux protocoles n'utilisent ni les mêmes fenêtres de test ni la même quantité d'entraînement.

### C. Interprétation

Pour la régression logistique, le Random Split obtient un score supérieur de 0.043 en moyenne.

Pour Random Forest, le Random Split obtient un score supérieur de 0.091.

Pour le CNN 1D, LOSO obtient au contraire un score supérieur de 0.042 environ.

Les différences ne suivent donc pas toutes la même direction.

### D. Comparaison statistique

Le contraste est calculé comme suit :

$$
\Delta=F1_{RandomSplit}-F1_{LOSO}
$$

| Modèle | Différence moyenne | ET différences | IC individuel 95 % | p corrigée |
|---|---:|---:|---:|---:|
| Régression logistique | +0.043 | 0.046 | [+0.026, +0.060] | 4.74e-05 |
| Random Forest | +0.091 | 0.078 | [+0.062, +0.120] | 1.78e-06 |
| CNN 1D | -0.042 | 0.067 | [-0.067, -0.017] | 0.00587 |

Les contrastes sont statistiquement distincts de zéro selon les calculs exploratoires du notebook. Cependant, les protocoles diffèrent en quantité d'entraînement et en fenêtres de test. La comparaison n'isole donc pas l'effet du seul découpage.

**Statut H1.1 : INCONCLUSIVE**

**Conclusion :** les performances observées diffèrent entre les protocoles, mais la comparaison ne permet pas d'isoler l'effet du découpage ni de confirmer que LOSO donne systématiquement un F1 Macro inférieur au Random Split.

## 5.2 H1.2 — CNN 1D vs modèles classiques

**Hypothèse H1.2 :** le CNN 1D obtient un F1 Macro différent de celui des modèles classiques d'apprentissage automatique sous évaluation LOSO.

### A. Objectif

Comparer les trois modèles sans augmentation, à 0°, sur les mêmes plis d'entraînement, de validation et de test et avec les mêmes graines.

Cette comparaison est plus équitable que la comparaison historique, car les modèles partagent les mêmes indices de plis.

### B. Résultats LOSO

| Modèle | F1 Macro moyen | Écart-type entre sujets |
|---|---:|---:|
| Régression logistique | 0.850 | 0.094 |
| Random Forest | 0.826 | 0.100 |
| CNN 1D | **0.900** | 0.116 |

Le CNN 1D obtient le meilleur F1 Macro moyen.

### C. Comment les entrées des modèles diffèrent-elles ?

La régression logistique et Random Forest utilisent 30 caractéristiques statistiques. Le CNN 1D reçoit directement les séquences temporelles de 128 instants et peut apprendre des motifs temporels qui ne sont pas nécessairement conservés dans les statistiques résumées. C'est une explication possible de l'écart observé, mais l'expérience ne démontre pas à elle seule sa cause.

### D. Comparaisons appariées

| Comparaison | Différence moyenne | Écart-type entre sujets | IC t individuel 95 % | p corrigée |
|---|---:|---:|---:|---:|
| CNN − Régression logistique | +0.050 | 0.092 | [+0.016, +0.084] | 0.0177 |
| CNN − Random Forest | +0.074 | 0.108 | [+0.034, +0.115] | 0.00232 |
| Random Forest − Régression logistique | -0.024 | 0.058 | [-0.046, -0.003] | 0.0814 |

Les deux comparaisons principales du CNN ont des intervalles qui excluent zéro et des p-values corrigées inférieures à 0,05.

Les tests restent exploratoires : les sujets d'entraînement se chevauchent entre les plis LOSO. Ils ne démontrent pas un effet causal indépendant de la famille de modèles.

**Statut H1.2 : SUPPORTED**

**Conclusion :** le CNN 1D obtient un F1 Macro supérieur à celui des deux modèles classiques dans la comparaison LOSO à plis identiques.

## 5.3 Conclusion QR1

| Hypothèse | Résultat |
|---|---|
| H1.1 — LOSO vs Random Split | **INCONCLUSIVE** |
| H1.2 — CNN vs modèles classiques | **SUPPORTED** |

Le CNN 1D présente les meilleures performances dans la comparaison LOSO. La comparaison Random Split–LOSO reste descriptive et ne permet pas d'affirmer que LOSO diminue systématiquement les performances.

---

# 6. QR2 — Robustesse aux rotations du smartphone

QR2 étudie si le CNN reste performant lorsque l'orientation des capteurs change.

Une rotation du smartphone modifie les coordonnées X, Y et Z mesurées par les capteurs. Le modèle peut alors avoir des difficultés à reconnaître une activité déjà apprise.

## 6.1 Simulation de rotation

Le notebook applique une rotation mathématique autour de l'axe Z :

$$
R_z(\theta)=
\begin{bmatrix}
\cos(\theta)&-\sin(\theta)&0\\
\sin(\theta)&\cos(\theta)&0\\
0&0&1
\end{bmatrix}
$$

Puis :

$$
V'=R_z(\theta)\times V
$$

Les angles testés sont :

$$
0^\circ,\ 15^\circ,\ 30^\circ,\ 45^\circ,\ 90^\circ,\ 180^\circ
$$

Il s'agit de rotations simulées des coordonnées des capteurs, pas d'une expérience physique de repositionnement du smartphone.

## 6.2 Stratégies d'augmentation

Le notebook compare six stratégies :

| Stratégie | Explication |
|---|---|
| Aucune | Données originales |
| Bruit | Ajout de bruit artificiel |
| Changement d'échelle | Modification de l'amplitude des signaux |
| Rotation | Rotation artificielle des signaux |
| Bruit + échelle | Combinaison du bruit et du changement d'échelle |
| Combinée | Combinaison des transformations |

Les expériences utilisent le même nombre de fenêtres et cinq époques. Pour les conditions augmentées, la moitié des fenêtres d'entraînement est transformée une fois, sans augmenter le nombre total de fenêtres.

## 6.3 Résultats des six stratégies

![Évolution du F1 macro du CNN pour les six stratégies d’augmentation selon l’angle de rotation simulée](reports/figures_readme/cnn-robustesse-rotations.png)

Les valeurs sont des moyennes ± écarts-types entre sujets.

| Augmentation | 0° | 15° | 30° | 45° | 90° | 180° |
|---|---:|---:|---:|---:|---:|---:|
| Aucune | 0.901 ± 0.114 | 0.736 ± 0.112 | 0.647 ± 0.102 | 0.570 ± 0.109 | 0.095 ± 0.049 | 0.053 ± 0.005 |
| Bruit | 0.901 ± 0.117 | 0.735 ± 0.113 | 0.646 ± 0.103 | 0.569 ± 0.108 | 0.095 ± 0.047 | 0.053 ± 0.005 |
| Changement d'échelle | 0.903 ± 0.111 | 0.750 ± 0.107 | 0.654 ± 0.099 | 0.578 ± 0.103 | 0.098 ± 0.051 | 0.053 ± 0.005 |
| Rotation | 0.845 ± 0.105 | 0.730 ± 0.099 | 0.666 ± 0.080 | 0.646 ± 0.106 | 0.572 ± 0.095 | 0.661 ± 0.114 |
| Bruit + échelle | 0.902 ± 0.111 | 0.750 ± 0.108 | 0.652 ± 0.100 | 0.575 ± 0.105 | 0.098 ± 0.052 | 0.053 ± 0.005 |
| Combinée | 0.842 ± 0.104 | 0.730 ± 0.103 | 0.662 ± 0.078 | 0.644 ± 0.105 | 0.564 ± 0.097 | 0.655 ± 0.112 |

Meilleure moyenne observée par angle :

| Angle | Meilleure stratégie | F1 Macro |
|---|---|---:|
| 0° | Changement d'échelle | 0.903 |
| 15° | Changement d'échelle | 0.750 |
| 30° | Rotation | 0.666 |
| 45° | Rotation | 0.646 |
| 90° | Rotation | 0.572 |
| 180° | Rotation | 0.661 |

Il n'existe pas une stratégie universellement meilleure. La rotation est particulièrement intéressante aux grands angles, tandis que les stratégies de bruit et d'échelle seules n'apportent pratiquement aucune protection à 90° et 180°.

## 6.4 H2.1 — Effet des rotations

**Hypothèse H2.1 :** les rotations simulées du capteur diminuent le F1 Macro par rapport à l'orientation d'origine.

### A. Protocole

Le CNN sans augmentation est évalué à 0° et aux cinq angles non nuls, avec les mêmes sujets de test et les mêmes graines.

Pour chaque sujet, les trois graines sont moyennées. Il y a donc 30 différences appariées, et non 90 sujets.

$$
\Delta F1=F1_{angle}-F1_{0^\circ}
$$

Une différence négative signifie une baisse de performance.

### B. Résultats

| Angle | Sujets | Graines/sujet | Différence moyenne | Écart-type | IC t 95 % | p corrigée | Statut |
|---|---:|---:|---:|---:|---:|---:|---|
| 15° | 30 | 3 | -0.165 | 0.102 | [-0.203, -0.127] | 4.92e-09 | SUPPORTED |
| 30° | 30 | 3 | -0.254 | 0.123 | [-0.300, -0.208] | 1.99e-11 | SUPPORTED |
| 45° | 30 | 3 | -0.331 | 0.141 | [-0.383, -0.278] | 9.14e-13 | SUPPORTED |
| 90° | 30 | 3 | -0.806 | 0.130 | [-0.855, -0.757] | 3.56e-24 | SUPPORTED |
| 180° | 30 | 3 | -0.848 | 0.112 | [-0.890, -0.806] | 1.18e-26 | SUPPORTED |

Les cinq intervalles de confiance excluent zéro dans la direction attendue. Les p-values bilatérales ont été corrigées par Bonferroni sur les cinq angles.

La règle de décision du notebook repose sur les intervalles de confiance individuels à 95 %. Les analyses restent exploratoires et peuvent être fragilisées par le chevauchement des sujets d'entraînement entre plis LOSO.

**Statut H2.1 : SUPPORTED**

**Conclusion :** les rotations simulées autour de Z diminuent significativement les performances du CNN sans augmentation.

## 6.5 H2.2 — Effet de l'augmentation par rotation

**Hypothèse H2.2 :** l'augmentation par rotation améliore le F1 Macro pour les grands angles par rapport à un entraînement sans augmentation.

### A. Protocole

On compare le CNN entraîné avec rotation au CNN entraîné sans augmentation, sur les mêmes sujets et les mêmes graines.

$$
\Delta F1=F1_{rotation}-F1_{sans\ augmentation}
$$

Une différence positive indique une amélioration avec l'augmentation par rotation.

### B. Résultats

| Angle | Différence moyenne | Écart-type | IC t 95 % | p corrigée | Interprétation |
|---|---:|---:|---:|---:|---|
| 0° | -0.056 | 0.072 | [-0.083, -0.029] | 0.00064 | Baisse, hors hypothèse |
| 90° | +0.477 | 0.098 | [+0.440, +0.514] | 2.09e-21 | Amélioration |
| 180° | +0.609 | 0.113 | [+0.566, +0.651] | 1.05e-22 | Amélioration |

À 0°, l'augmentation par rotation diminue légèrement le F1 Macro.

À 90°, elle apporte une amélioration moyenne de 0.477.

À 180°, elle apporte une amélioration moyenne de 0.609.

La décision de H2.2 porte sur les grands angles 90° et 180°. La ligne à 0° décrit le compromis : une petite perte sur l'orientation normale contre une meilleure robustesse aux rotations importantes.

**Statut H2.2 : SUPPORTED**

**Conclusion :** l'augmentation par rotation améliore considérablement la robustesse du CNN pour les rotations simulées de 90° et 180°.

## 6.6 Analyse des erreurs par activité

Le notebook analyse les F1 par classe à 0° et 90° pour le CNN sans augmentation.

| Activité | F1 à 0° : moyenne ± ET | F1 à 90° : moyenne ± ET |
|---|---:|---:|
| Marche | 0.898 ± 0.206 | 0.009 ± 0.030 |
| Montée des escaliers | 0.942 ± 0.099 | 0.201 ± 0.224 |
| Descente des escaliers | 0.923 ± 0.157 | 0.026 ± 0.066 |
| Assis | 0.832 ± 0.170 | 0.015 ± 0.066 |
| Debout | 0.815 ± 0.216 | 0.000 ± 0.000 |
| Allongé | 0.995 ± 0.020 | 0.320 ± 0.049 |

La rotation de 90° affecte fortement toutes les activités. La classe « debout » atteint un F1 de 0, tandis que « allongé » conserve le meilleur F1 à 90° parmi les six classes.

Une matrice de confusion compare les classes réelles et prédites. Dans le notebook, les matrices sont normalisées par ligne et les résultats sont moyennés avec le même poids pour les plis sujet-graine.

![Matrice de confusion du CNN sans augmentation à 0°, avec les activités réelles en ligne et les prédictions en colonne](reports/figures_readme/cnn-confusion-0.png)

![Matrice de confusion du CNN sans augmentation à 90°, où plusieurs activités sont prédites comme allongé](reports/figures_readme/cnn-confusion-90.png)

## 6.6 bis Étude complémentaire des positions — PAMAP2

Cette étude est distincte des rotations simulées sur UCI-HAR. Les modèles sont entraînés sur le capteur de poitrine et évalués sur les capteurs de poitrine, de poignet et de cheville des mêmes sujets réservés. Elle comprend huit sujets admissibles et trois graines ; le neuvième sujet a été exclu selon le critère de disponibilité des six activités. Chaque valeur est une moyenne ± un écart-type entre sujets, après moyenne des graines pour chaque sujet.

| Modèle et augmentation | Poitrine | Poignet | Cheville |
|---|---:|---:|---:|
| Régression logistique | 0.695 ± 0.116 | 0.209 ± 0.082 | 0.167 ± 0.049 |
| CNN sans augmentation | 0.657 ± 0.143 | 0.204 ± 0.064 | 0.102 ± 0.046 |
| CNN avec rotation | 0.612 ± 0.118 | 0.319 ± 0.077 | 0.236 ± 0.034 |

![F1 macro moyen et écart-type entre huit sujets pour les trois modèles testés à la poitrine, au poignet et à la cheville](reports/figures_readme/pamap2-positions.png)

Dans cette expérience, l'augmentation par rotation améliore le F1 moyen du CNN de 0.115 au poignet et de 0.135 à la cheville, tandis que le F1 sur la poitrine baisse d'environ 0.045. Les scores restent plus faibles aux deux autres positions. Ces résultats sont exploratoires : les IMU sont portées simultanément et ne représentent pas le déplacement d'un même smartphone en poche. Les méthodes et limites figurent dans le [rapport PAMAP2](reports/EMB2_positions_pamap2_20261128.md).

## 6.7 Conclusion QR2

| Hypothèse | Résultat |
|---|---|
| H2.1 — Effet négatif des rotations | **SUPPORTED** |
| H2.2 — Amélioration par augmentation de rotation | **SUPPORTED** |

Les rotations simulées autour de Z peuvent fortement diminuer les performances du CNN. L'augmentation par rotation améliore considérablement la robustesse aux grands angles. Ces résultats ne démontrent toutefois pas la robustesse à un repositionnement physique du smartphone.

---

# 7. QR3 — Déploiement embarqué et quantification

QR3 étudie la possibilité d'utiliser le modèle sur un appareil mobile.

Les critères étudiés sont la taille du modèle, les performances prédictives, la latence et la mémoire.

## 7.1 Float32 et INT8

**Float32** représente les poids avec 32 bits. **INT8** les représente avec 8 bits.

La quantification INT8 cherche à réduire la taille du modèle et à faciliter son exécution sur un appareil mobile.

### A. Export historique sur un sujet

Le notebook présente un export historique pour le sujet 1, graine 11, avec 347 fenêtres de test. La calibration INT8 utilise jusqu'à 256 fenêtres provenant de l'entraînement uniquement.

| Format | Taille du fichier | F1 Macro à 0° | Accord avec Keras |
|---|---:|---:|---:|
| Float32 | 70 592 octets | 0.997 | 100.0 % |
| INT8 | 27 264 octets | 0.997 | 100.0 % |

Réduction de taille :

$$
Reduction=\frac{70592-27264}{70592}\times100=61.4\%
$$

Pour la rotation simulée à 90° :

| Angle | F1 Keras | F1 INT8 | Accord INT8/Keras | Fenêtres |
|---|---:|---:|---:|---:|
| 0° | 0.997 | 0.997 | 100.0 % | 347 |
| 90° | 0.761 | 0.797 | 95.4 % | 347 |

L'accord avec Keras représente le pourcentage de prédictions pour lesquelles les deux modèles prédisent la même classe. Ce n'est pas l'accuracy par rapport aux vraies étiquettes.

Cet export historique sur un seul sujet est distinct de l'évaluation multi-sujets.

## 7.2 Évaluation multi-sujets de la quantification

La campagne multi-sujets compare Float32 et INT8 sur les plis LOSO.

| Format | F1 Macro moyen ± ET sujets | Taille observée | Accord moyen avec Keras |
|---|---:|---:|---:|
| Float32 | 0.900 ± 0.116 | 70 592 octets | 100.0 % |
| INT8 | 0.901 ± 0.115 | 27 264 octets | 99.6 % |

Le contraste apparié est :

| Comparaison | Différence moyenne | ET différences | IC individuel 95 % | p corrigée |
|---|---:|---:|---:|---:|
| INT8 − Float32 | +0.000 | 0.004 | [-0.001, +0.002] | 0.649 |

La différence est pratiquement nulle à la précision affichée. La p-value ne permet pas de détecter une différence statistiquement significative.

Cela ne constitue pas une preuve formelle d'équivalence : il aurait fallu définir une marge d'équivalence acceptable avant l'expérience.

**Statut H3.1 : PARTIALLY SUPPORTED**

**Conclusion :** INT8 réduit la taille du fichier de 61,4 % et conserve des performances prédictives très proches de Float32. Aucun seuil d'acceptabilité de la perte prédictive n'avait toutefois été défini avant l'analyse.

## 7.3 Intégration Flutter et Android

Le notebook présente l'intégration du modèle INT8 dans une application Flutter.

Les éléments cités sont notamment :

- `main_native.dart` : chargement du modèle et utilisation de l'interpréteur TensorFlow Lite ;
- `pipeline.dart` : préparation des données, fenêtrage et quantification.

Le pipeline général est :

1. Collecte des données de l'accéléromètre et du gyroscope.
2. Préparation et fenêtrage des signaux.
3. Quantification et préparation de l'entrée.
4. Inférence avec TensorFlow Lite INT8.
5. Affichage de l'activité prédite.

Le notebook signale que le filtrage original utilisé dans UCI-HAR n'est pas reproduit dans l'application Flutter. Les flux des capteurs sont également combinés par minuterie. Le pipeline mobile n'est donc pas encore parfaitement identique au pipeline expérimental.

Un rapport historique mentionne une latence affichée de 3,7 ms, mais les données brutes de cet essai ne sont pas archivées. Cette valeur isolée ne doit pas être présentée comme une mesure complète validée.

## 7.4 Benchmark sur ordinateur hôte

Le benchmark sur ordinateur utilise 50 itérations de préchauffage et 500 itérations chronométrées.

| Modèle | Moyenne (ms) | Médiane (ms) | p95 (ms) | Variation RSS (octets) | Pic RSS processus (octets) |
|---|---:|---:|---:|---:|---:|
| Keras | 12.174 | 11.489 | 17.717 | 12 034 048 | 640 765 952 |
| TFLite Float32 | 0.061 | 0.054 | 0.103 | 4 096 000 | 640 729 088 |
| TFLite INT8 | 0.043 | 0.043 | 0.064 | 4 268 032 | 641 277 952 |

TFLite INT8 présente la latence moyenne la plus faible dans ce benchmark sur CPU hôte.

Ces mesures ne sont pas des mesures Android. Elles concernent le CPU de l'ordinateur et un sujet de test prédéfini.

La RSS (*Resident Set Size*) correspond à la mémoire physique résidente du processus, et non à la mémoire du modèle seul.

## 7.5 Benchmark sur téléphone Android

Le notebook présente deux séries de trois sessions sur un téléphone réel. Les tableaux A et B ci-dessous concernent la première série ; la seconde est présentée dans la partie D.

| Caractéristique | Valeur |
|---|---|
| Téléphone | Xiaomi 23090RA98G |
| Android | 16 |
| SoC | MT6886 |
| Runtime TFLite | 2.20.0-dev0+selfbuilt |
| Build | Debug ARM64 |

Chaque session utilise 50 appels de préchauffage et 500 appels chronométrés de `invoke()`.

### A. Latence

| Session | Moyenne (ms) | Médiane (ms) | p95 (ms) |
|---|---:|---:|---:|
| 1 | 0.1298 | 0.078 | 0.225 |
| 2 | 0.1070 | 0.076 | 0.213 |
| 3 | 0.1041 | 0.076 | 0.223 |

Moyenne des moyennes de session :

$$
0.1136\pm0.0141\ ms
$$

Le p95 est le 95e percentile : 95 % des appels chronométrés ont une latence inférieure ou égale à cette valeur.

### B. Mémoire

| Session | PSS maximale échantillonnée (MiB) | Pic RSS processus (MiB) |
|---|---:|---:|
| 1 | 348.28 | 422.68 |
| 2 | 359.53 | 429.86 |
| 3 | 357.72 | 430.89 |

**PSS** (*Proportional Set Size*) tient compte de la répartition de la mémoire partagée. La valeur indiquée est le maximum parmi les échantillons disponibles, et non nécessairement le pic réel.

**RSS** (*Resident Set Size*) mesure la mémoire physique résidente. Ici, le pic correspond au processus entier depuis son démarrage, pas au modèle seul.

### C. Limites des mesures

Les mesures de latence Android concernent uniquement :

```python
interpreter.invoke()
```

Elles n'incluent pas :

- la récupération des données des capteurs ;
- le transfert des données ;
- le prétraitement ;
- le fenêtrage ;
- la synchronisation des capteurs.

Elles ne représentent donc pas le temps total nécessaire pour reconnaître une activité.

Les mesures concernent un seul téléphone, une version Debug et des entrées synthétiques.

### D. Nouvelles sessions Android

Une seconde série utilise le même téléphone et le modèle INT8, avec 50 préchauffages et 500 appels `invoke()` par session :

| Session | Moyenne (ms) | Médiane (ms) | p95 (ms) | PSS max échantillonnée (MiB) |
|---|---:|---:|---:|---:|
| 1 | 0.1016 | 0.078 | 0.203 | 346.85 |
| 2 | 0.0913 | 0.076 | 0.157 | 365.31 |
| 3 | 0.0864 | 0.075 | 0.123 | 357.37 |

![Latence p95 de l’appel d’inférence et PSS maximale échantillonnée pour les deux séries de trois sessions Android](reports/figures_readme/android-latence-memoire.png)

La moyenne des moyennes est de **0.0931 ± 0.0078 ms**. Les trois sessions respectent les objectifs exploratoires fixés avant cette seconde série : p95 de `invoke()` au plus 128 ms et PSS maximale échantillonnée au plus 512 MiB. Ces objectifs ont toutefois été choisis après consultation des premières mesures. Ils ne prouvent ni l'acceptabilité générale ni la latence de bout en bout ; le F1 sur des activités réelles n'a pas été mesuré. Voir les [critères](reports/android_seuils_20261128.md) et le [rapport des nouvelles mesures](reports/EMB2_android_nouvelles_mesures_20261128.md).

## 7.6 H3.1 — Quantification INT8

**Hypothèse H3.1 :** la quantification INT8 réduit la taille du modèle tout en conservant des performances prédictives acceptables.

Les résultats montrent une réduction de taille de 61,4 % et des performances très proches de Float32.

Cependant, aucun seuil de perte prédictive acceptable n'a été défini avant l'analyse. L'accord entre les modèles ne remplace pas l'évaluation de la qualité par rapport aux vraies étiquettes.

**Statut H3.1 : PARTIALLY SUPPORTED**

## 7.7 H3.2 — Latence et mémoire Android

**Hypothèse H3.2 :** le modèle déployé atteint une latence d'inférence et une consommation de RAM acceptables sur un appareil Android.

La première série comprend trois sessions Android validées, avec une moyenne des moyennes de latence de 0.1136 ± 0.0141 ms. Une seconde série de trois sessions est décrite en section 7.5.D.

Aucun seuil d'acceptabilité de latence ou de mémoire n'a été documenté avant la première série. Les objectifs exploratoires de la seconde ont été définis après examen de ces premiers résultats. Les mesures concernent un seul appareil, une version Debug et une entrée synthétique.

**Statut H3.2 : INCONCLUSIVE**

**Conclusion :** les mesures Android sont disponibles, mais elles ne suffisent pas à établir formellement l'acceptabilité du déploiement.

## 7.8 Conclusion QR3

| Hypothèse | Résultat |
|---|---|
| H3.1 — Quantification INT8 | **PARTIALLY SUPPORTED** |
| H3.2 — Latence et mémoire Android | **INCONCLUSIVE** |

---

# 8. Tableau final des six hypothèses

| Hypothèse | Question de recherche | Expérience principale | Preuves numériques principales | Statut |
|---|---|---|---|---|
| H1.1 | QR1 | Séparation aléatoire purgée vs LOSO apparié | Δ aléatoire − LOSO : logistique +0.043 ; forêt +0.091 ; CNN -0.042 | **INCONCLUSIVE** |
| H1.2 | QR1 | CNN et modèles classiques sur mêmes plis LOSO | CNN − logistique : +0.050, p corrigée 0.0177 ; CNN − forêt : +0.074, p corrigée 0.00232 | **SUPPORTED** |
| H2.1 | QR2 | CNN sans augmentation : angles simulés vs 0° | À 90° : Δ -0.806, IC [-0.855, -0.757] ; 30 sujets | **SUPPORTED** |
| H2.2 | QR2 | Rotation vs aucune augmentation, mêmes sujets | Δ : 0° -0.056 ; 90° +0.477 ; 180° +0.609 | **SUPPORTED** |
| H3.1 | QR3 | Float32 vs INT8 sur les plis LOSO | Float32 : 70 592 octets, F1 0.900 ± 0.116 ; INT8 : 27 264 octets, F1 0.901 ± 0.115 | **PARTIALLY SUPPORTED** |
| H3.2 | QR3 | Latence `invoke()` et mémoire Android | Première série : 3 sessions ; 0.1136 ± 0.0141 ms ; PSS max échantillonnée 359.53 MiB | **INCONCLUSIVE** |

## 8.1 Justification des statuts

- **H1.1 :** les contrastes ne remplissent pas tous le même critère de décision ; les tailles d'entraînement et les fenêtres de test diffèrent.
- **H1.2 :** les deux contrastes principaux excluent zéro et leurs p-values corrigées sont inférieures à 0,05.
- **H2.1 :** décision exploratoire fondée sur les IC individuels des cinq angles simulés ; les p-values corrigées sont présentées séparément.
- **H2.2 :** décision exploratoire fondée sur les IC individuels à 90° et 180° ; les p-values corrigées sont présentées séparément.
- **H3.1 :** INT8 réduit la taille, mais aucun seuil de perte prédictive acceptable n'a été prédéfini.
- **H3.2 :** aucun seuil de latence ou de mémoire n'a été prédéfini pour la première série ; les objectifs de la seconde ont été choisis après examen des premières mesures. Les deux séries concernent un seul appareil.

---

# 9. Discussion générale

## QR1 — Généralisation

Le CNN 1D obtient un F1 Macro moyen de 0.900 en LOSO et dépasse la régression logistique (0.850) et Random Forest (0.826).

La comparaison entre Random Split et LOSO reste descriptive, car les quantités d'entraînement et les fenêtres de test diffèrent.

## QR2 — Robustesse

Sans augmentation, le CNN passe de 0.901 à 0° à 0.095 à 90° et 0.053 à 180°.

Avec augmentation par rotation, il atteint 0.572 à 90° et 0.661 à 180°.

L'augmentation par rotation constitue donc le résultat expérimental central concernant la robustesse aux grands angles simulés.

## QR3 — Déploiement

INT8 réduit la taille du modèle de 61,4 % et conserve des performances prédictives très proches de Float32.

L'intégration Flutter et les mesures Android montrent que le modèle peut être exécuté sur un téléphone. Cependant, le pipeline complet, les performances de bout en bout et les seuils d'acceptabilité doivent encore être validés.

---

# 10. Limites et travaux futurs

## 10.1 Séparation aléatoire

La séparation aléatoire conserve les mêmes personnes dans les ensembles d'entraînement et de test. Même après suppression des chevauchements détectés, l'indépendance complète des fenêtres n'est pas garantie.

## 10.2 Reproductibilité

Il faut continuer à archiver les versions logicielles, le matériel, les indices des données, les normalisations, les configurations et les empreintes des expériences.

## 10.3 Déplacements physiques du smartphone

Il faut réaliser de nouvelles expériences avec des smartphones placés à la taille, dans une poche, dans la main ou dans un sac. Ces expériences devraient réserver des personnes entières au test.

## 10.4 Amélioration du déploiement Android

Il faut définir les seuils de latence et de mémoire avant les prochains benchmarks. Il faut également mesurer le temps de bout en bout, vérifier la synchronisation et la fréquence des capteurs et reproduire le filtrage utilisé dans UCI-HAR.

## 10.5 Généralisation de la quantification

Il faut tester le modèle INT8 sur plusieurs téléphones et avec des enregistrements indépendants en conditions réelles.

---

# 11. Questions possibles pour la soutenance

### Q1. Pourquoi utiliser un CNN 1D au lieu d'un CNN 2D ?

Parce que les données sont des séries temporelles. Le CNN 1D apprend les motifs temporels des signaux de l'accéléromètre et du gyroscope.

### Q2. Pourquoi utiliser LOSO ?

Pour tester la capacité du modèle à reconnaître les activités d'une personne totalement inconnue pendant l'entraînement.

### Q3. Pourquoi utiliser trois graines ?

Pour étudier la variabilité liée aux choix aléatoires de l'expérience et éviter de dépendre d'une seule initialisation ou séparation.

### Q4. Pourquoi utiliser Data Augmentation ?

Pour générer des variations artificielles des signaux et rendre le modèle plus robuste aux changements d'orientation.

### Q5. Pourquoi la rotation diminue-t-elle les performances à 0° ?

L'augmentation modifie les données d'entraînement et peut créer un compromis avec la performance sur l'orientation originale. C'est une explication possible de la baisse observée ; l'expérience n'établit pas son mécanisme exact.

### Q6. Pourquoi utiliser INT8 ?

Pour réduire la taille du modèle et faciliter son exécution sur des appareils mobiles.

### Q7. Est-ce que 61,4 % de réduction signifie 61,4 % de RAM économisée ?

Non. Cela concerne la taille du fichier modèle, pas la mémoire RAM utilisée pendant l'exécution.

### Q8. Le modèle est-il prêt pour une application mobile ?

Une intégration Flutter et des mesures Android préliminaires existent. Cependant, il faut encore valider le pipeline complet, les performances de bout en bout et les seuils de mémoire et de latence.

### Q9. Quelle est la principale contribution scientifique du projet ?

L'étude expérimentale de la généralisation du CNN 1D à des sujets inconnus, de sa robustesse aux rotations simulées et de sa conversion en modèle INT8 pour le déploiement mobile.

---

# 12. Les trois résultats essentiels à retenir

## QR1 — Généralisation

**F1 Macro CNN 1D : 0.900**

Le CNN 1D obtient un F1 Macro moyen de 0.900 en LOSO.

## QR2 — Robustesse

**F1 à 180° : 0.053 → 0.661**

L'augmentation par rotation améliore fortement le F1 Macro à 180°.

## QR3 — Déploiement

**Réduction de taille : 61,4 %**

INT8 réduit la taille du modèle de 61,4 %, avec un F1 Macro pratiquement identique à Float32.

---

## Conclusion finale

Le projet étudie trois dimensions complémentaires de la reconnaissance des activités humaines :

1. **Généralisation :** le CNN 1D obtient les meilleures performances parmi les modèles comparés en LOSO.
2. **Robustesse :** l'augmentation par rotation améliore considérablement la reconnaissance lorsque l'orientation du smartphone change dans les simulations.
3. **Déploiement :** la quantification INT8 réduit fortement la taille du modèle tout en conservant des performances prédictives très proches de Float32.
c
Pour l'article scientifique, QR1 peut être présenté comme une étude de généralisation, QR2 comme la contribution expérimentale principale sur la robustesse et QR3 comme une étude de faisabilité du déploiement embarqué.

Les limites méthodologiques doivent être conservées dans l'article : elles précisent la portée réelle des résultats et renforcent la rigueur scientifique du travail.
