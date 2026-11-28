# Audit scientifique et technique final du notebook EMB-2

## Périmètre et modifications

L'audit porte sur `notebooks/00_EMB2_Projet_Complet.ipynb`, les modules de lecture et d'analyse pertinents, les résultats archivés et les rapports existants. Le notebook garde son organisation QR1–QR3 et réutilise les expériences enregistrées ; aucun modèle n'a été réentraîné et aucun nouveau benchmark Android n'a été lancé.

- H1.1 réutilise l'objet d'analyse vérifié en section 4.2 au lieu de relire et revérifier `analysis.json` et ses campagnes. Les scores regroupés par graine sont également tirés de cet objet ; leur agrégation reste distincte de celle par sujet. Les expériences historiques et les nouveaux plis sont identifiés séparément.
- H1.2 conserve la comparaison historique comme résultat descriptif, sans lui attribuer un statut final. Le statut repose uniquement sur la comparaison récente des trois modèles sur les mêmes plis ; lorsque cette analyse manque, il devient `NOT TESTED`.
- H3.1 utilise la campagne multi-sujets comme preuve principale ; l'export sur un sujet reste présenté séparément. En l'absence de l'analyse multi-sujets, son statut est `NOT TESTED`.
- H3.2 vérifie les trois fichiers bruts, les résumés de latence et la mémoire échantillonnée avant d'attribuer `INCONCLUSIVE`. Si le résumé ou des fichiers bruts manquent, le statut devient `NOT TESTED`. Une incohérence d'intégrité dans des fichiers présents interrompt l'exécution.
- Le tableau final indique la question, l'expérience principale, les preuves numériques, le statut et ses raisons. Les libellés des conclusions et les descriptions Android ont été alignés sur les données effectivement disponibles.
- La sauvegarde précédente est `notebooks/00_EMB2_Projet_Complet.avant_audit_code_20261128_005534.ipynb`. Le notebook `00_EMB2_Projet_Complet_execute.ipynb` n'a pas été modifié.

## Évaluation finale des hypothèses

Les F1 moyens et écarts-types sont calculés entre sujets, après moyenne des trois graines par sujet, sauf mention contraire. Les différences sont appariées par sujet.

| Hypothèse | Statut | Preuve principale et raison |
|---|---|---|
| H1.1 — aléatoire purgé vs LOSO | INCONCLUSIVE | Δ aléatoire − LOSO : logistique +0,043 ; forêt +0,091 ; CNN −0,042. Les contrastes ne vont pas tous dans le même sens ; la taille d'entraînement et les fenêtres de test diffèrent aussi. |
| H1.2 — CNN vs modèles classiques | SUPPORTED | Sur les mêmes plis, Δ CNN − logistique +0,050, p corrigée 0,0177 ; Δ CNN − forêt +0,074, p corrigée 0,00232. Les deux contrastes satisfont la règle exploratoire définie dans le notebook. |
| H2.1 — effet de la rotation | SUPPORTED | À 90°, Δ −0,806, IC individuel à 95 % [−0,855 ; −0,757]. La règle exploratoire est satisfaite pour les angles simulés examinés. |
| H2.2 — augmentation par rotation | SUPPORTED | Δ rotation − aucune : +0,477 à 90° et +0,609 à 180° ; à 0°, −0,056. La décision exploratoire concerne les deux grands angles. |
| H3.1 — quantification INT8 | PARTIALLY SUPPORTED | Float32 : 70 592 o et F1 0,900 ± 0,116 ; INT8 : 27 264 o et F1 0,901 ± 0,115. La réduction de taille est observée, mais aucun seuil préalable de perte acceptable ne permet de conclure formellement à l'équivalence des performances. |
| H3.2 — latence et mémoire Android | INCONCLUSIVE | Trois sessions sur un téléphone : moyenne des moyennes `invoke()` 0,1136 ± 0,0141 ms ; PSS maximale échantillonnée 359,53 MiB. Aucun seuil d'acceptabilité n'avait été fixé avant ces mesures. |

`SUPPORTED` décrit les règles de décision exploratoires effectivement utilisées, pas une validation confirmatoire. Pour H2, les statuts reposent sur les IC individuels non corrigés ; les valeurs p corrigées par Bonferroni sont affichées séparément. Les contrastes ne sont pas préenregistrés et les ensembles d'entraînement LOSO se chevauchent. Pour H1.1 et H1.2, les p corrigées et les IC individuels sont pris en compte selon les règles explicitées dans le notebook.

## Validation exécutée

- Validation du format du notebook et de la syntaxe des cellules, puis exécution complète de 55 cellules depuis la racine du projet et depuis `notebooks/`. Aucune cellule en erreur dans le notebook enregistré.
- Huit sorties PNG décodées et vérifiées ; 29 sorties Markdown et les six statuts finaux contrôlés. Ces vérifications techniques ne remplacent pas une revue visuelle de chaque figure par l'auteur.
- Recalcul de `src.analyze_fair` dans un répertoire temporaire, sans entraînement : contrôle des configurations, des indices et de la séparation des sujets, des indices de calibration, des recouvrements détectés, des matrices de confusion, des tailles et des empreintes de campagne. Les statistiques recalculées concordent avec `fair_analysis_v1/analysis.json` à une tolérance de 1e-12 ; les chemins de l'analyse ne servent pas à la comparaison.
- Exécution isolée sans analyse équitable ni benchmark Android : H1.1, H1.2, H3.1 et H3.2 sont `NOT TESTED`. En retirant un CSV historique obligatoire dans une copie de travail isolée, l'exécution s'arrête avec une erreur explicite.
- `../.venv/bin/python -m pytest -q -p no:cacheprovider` : **19 tests réussis**, dont des tests pour un résumé Android manquant, des fichiers bruts Android manquants et l'absence de comparaison équitable H1.2.
- Empreintes SHA-256 vérifiées avant/après pour **1 512 fichiers** sous `experiments/results/` et `artifacts/`, ainsi que le notebook exécuté historique : aucune modification détectée.

## Cohérence scientifique et limites restantes

- Les enregistrements UCI-HAR utilisés concernent un téléphone porté à la taille. Les rotations numériques autour de Z ne démontrent pas la robustesse à un déplacement réel dans une poche, la main ou un sac.
- La séparation aléatoire purgée reste intra-sujet et n'utilise ni les mêmes fenêtres de test ni la même quantité d'entraînement que LOSO. Elle ne mesure donc pas isolément l'effet causal du découpage. Les frontières de tous les enregistrements ne sont pas connues ; la purge des recouvrements détectés ne prouve pas une indépendance totale.
- Les affectations historiques de certains plis et les empreintes de code anciennes ne sont pas toutes archivées. La comparaison historique des familles de modèles reste descriptive ; la nouvelle campagne appariée est la preuve principale pour H1.2.
- L'accord de prédiction avec Keras est distinct du F1 calculé contre les étiquettes réelles. L'absence de différence statistiquement détectée ne prouve pas l'équivalence Float32–INT8 sans marge d'équivalence prédéfinie.
- Les trois sessions Android sont des redémarrages sur un seul appareil, en version debug, avec une entrée synthétique. Le chronométrage couvre uniquement `invoke()`, pas la chaîne capteurs–prétraitement–inférence complète. La PSS échantillonnée et le pic RSS concernent le processus de l'application, pas le seul modèle ; un pic bref de PSS peut être manqué. Aucune évaluation Android étiquetée en conditions réelles n'a été établie.
- L'environnement courant est affiché par le notebook, mais ne prouve pas l'environnement historique. Les résultats méritent une réplication sur d'autres personnes, appareils et jeux de données, avec contrastes, marges et seuils définis à l'avance.

## Aptitude à préparer un article

Le notebook peut servir de base à un article scientifique de 8 à 12 pages **à condition de présenter les résultats comme exploratoires et de conserver les limites ci-dessus**. Il ne suffit pas à démontrer une robustesse à des placements physiques réels, une équivalence de quantification ou une acceptabilité générale sur mobile. Les critères, mesures complémentaires et validations sur plusieurs appareils restent à définir et exécuter avant de telles affirmations.
