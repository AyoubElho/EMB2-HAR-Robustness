> **Mise à jour :** les nouvelles campagnes LOSO et aléatoire purgée sont analysées dans [EMB2_experiences_supplementaires.md](EMB2_experiences_supplementaires.md). Le texte ci-dessous constitue un état historique et peut décrire des travaux désormais terminés ; trois mesures Android préliminaires sont détaillées dans [EMB2_benchmark_android.md](EMB2_benchmark_android.md) ; leur acceptabilité reste indéterminée.

# Revue scientifique finale du notebook EMB-2

**Périmètre :** `notebooks/00_EMB2_Projet_Complet.ipynb`, résultats disponibles dans le dépôt et protocole Android proposé. Les conclusions ci-dessous ne représentent pas une nouvelle campagne d'entraînement ni une mesure sur téléphone.

## Modifications et qualité scientifique

- Ajout d'une notice précisant que le notebook lit et vérifie les résultats existants sans réentraîner les modèles. Les chemins sont construits à partir de la racine du projet ; l'exécution a été vérifiée depuis la racine et depuis `notebooks/`.
- Vérification stricte des 3 240 combinaisons CNN et des 1 080 combinaisons des baselines, de l'absence de doublons, de l'accord JSON/CSV et des résumés F1. Les 540 historiques disponibles contiennent chacun cinq valeurs de perte. Les fichiers expérimentaux de campagne sont obligatoires et leur absence produit un message explicite ; les données locales d'exploration, historiques, figure existante, export et benchmark hôte sont traités comme facultatifs.
- Remplacement des conclusions H2 imposées par des assertions par des classements calculés à partir des intervalles : **SUPPORTED** dans la direction attendue avec IC excluant zéro ; **NOT SUPPORTED** dans la direction opposée avec IC excluant zéro ; **INCONCLUSIVE** lorsque l'IC contient zéro ou lorsque les contrastes ont des statuts différents ; **NOT TESTED** si les données nécessaires manquent. Les assertions restantes contrôlent l'intégrité des données et du protocole.
- Ajout d'un tableau final généré à partir des résultats et des conclusions du notebook, d'une discussion par question de recherche et de travaux futurs. La comparaison CNN–baselines reste descriptive car les affectations historiques de validation et les versions de code ne sont pas archivées.
- Clarification entre orientation synthétique et position réelle, F1 macro et exactitude, accord entre modèles et qualité contre les étiquettes, taille du fichier et mémoire à l'exécution, mesures sur ordinateur et sur Android. L'ancien pilote à trois sujets n'est pas confondu avec la campagne complète.
- Création de `reports/android_benchmark_protocol.md`. Il décrit un essai futur, ses métadonnées, ses mesures, ses seuils à définir avant collecte et ses limites ; il ne prétend pas que le benchmark Android a été exécuté.

## Méthodologie statistique

Pour chaque contraste, le notebook calcule d'abord la moyenne des trois graines pour chaque sujet, puis la différence entre les deux conditions pour chacun des 30 sujets. Il affiche le nombre de sujets et de graines, la différence moyenne, l'écart-type d'échantillon des différences, l'intervalle t bilatéral individuel à 95 %, le sens de l'effet et si l'intervalle contient zéro.

Les tests t appariés bilatéraux fournissent également des valeurs p. Une correction de Bonferroni est appliquée séparément aux cinq comparaisons de H2.1 et aux trois comparaisons présentées pour H2.2, y compris 0°. Les IC restent **individuels et non corrigés** ; conformément à la règle demandée, les statuts sont calculés à partir de ces IC et non des valeurs p corrigées. Il est donc possible qu'une classification par IC et une décision sur p corrigée diffèrent. H2.2 est évaluée sur 90° et 180° ; 0° documente le compromis en condition normale.

Les contrastes n'ont pas été préenregistrés. Les intervalles et tests supposent notamment une indépendance et une approximation t qui peuvent être fragilisées par le chevauchement des ensembles d'entraînement entre plis LOSO. Ils sont **exploratoires**, sans valeur confirmatoire automatique ni preuve de transfert aux placements physiques.

## Bilan des six hypothèses

| Hypothèse | Statut du notebook | Éléments vérifiés et limites |
|---|---|---|
| H1.1 — LOSO contre séparation aléatoire | NOT TESTED | Aucun résultat de séparation aléatoire comparable trouvé. |
| H1.2 — CNN contre modèles classiques | PARTIALLY SUPPORTED | À 0°, F1 moyen CNN 0,901 ; logistique 0,850 ; forêt 0,826. Différences appariées descriptives CNN–logistique +0,050 et CNN–forêt +0,075 ; plis historiques et versions non archivés. |
| H2.1 — Effet de rotation | SUPPORTED | Les cinq différences avec 0° sont négatives et leurs IC individuels excluent zéro dans les résultats observés. Conclusion limitée aux rotations Z simulées et exploratoire. |
| H2.2 — Augmentation par rotation | SUPPORTED | Différence rotation–aucune : +0,477 à 90° et +0,609 à 180°, IC individuels positifs ; −0,056 à 0°. Résultat exploratoire, pas preuve de robustesse au repositionnement réel. |
| H3.1 — Quantification INT8 | PARTIALLY SUPPORTED | Fichiers float 70 592 octets et INT8 27 264 octets ; comparaison F1 sur 347 fenêtres d'un sujet. Aucun seuil d'acceptabilité ni test étendu n'établit une qualité généralisable. |
| H3.2 — Latence et RAM Android | NOT TESTED | Aucune distribution reproductible de latence Android ni mesure archivée du pic de RAM de l'application. |

Le statut SUPPORTED décrit la règle de classement exploratoire demandée, et non une confirmation définitive. Le F1 macro moyen et sa dispersion sont calculés après moyenne des graines par sujet. Les intervalles de H1.2 sont descriptifs et ne démontrent pas la supériorité contrôlée d'un modèle.

## Exigences et expériences restantes

1. Réaliser une comparaison random split/LOSO contrôlée et documenter le risque de fenêtres chevauchantes dans les deux ensembles.
2. Comparer à nouveau les familles de modèles sur les mêmes plis externes et internes, graines, prétraitements et règles de sélection ; archiver les sujets par pli, la version du code, la configuration et le matériel.
3. Évaluer des placements physiques réels avec des sujets réservés au test ; UCI-HAR ne contient ici qu'un téléphone fixé à la taille et les rotations simulées ne reproduisent pas un déplacement en poche, main ou sac.
4. Définir avant essai les seuils et mesurer sur appareil Android la latence et le pic mémoire selon `android_benchmark_protocol.md`, en vérifiant le prétraitement et la synchronisation des capteurs.
5. Comparer float et INT8 contre des étiquettes sur plusieurs sujets inconnus et appareils ; enregistrer séparément l'accord entre modèles et les métriques de classification.

## Validation

- Notebook JSON conforme et syntaxe Python de toutes les cellules vérifiée.
- Exécution complète des 33 cellules depuis la racine du projet et depuis `notebooks/` ; sept figures générées dans l'environnement disponible.
- Exécution supplémentaire dans un dépôt temporaire avec données d'exploration, historiques, figure, export et benchmark facultatifs absents ; analyse principale terminée et H3.1 indiqué NOT TESTED. L'absence d'un CSV obligatoire a produit le message explicite attendu.
- Les calculs appariés, les directions opposées, les IC contenant zéro, les données indisponibles et la correction de Bonferroni sont couverts par `tests/test_notebook_statistics.py`. **11 tests Python passent.**
- Le notebook a été sauvegardé avant modification dans `notebooks/00_EMB2_Projet_Complet.avant_revue_finale.ipynb`. La version `00_EMB2_Projet_Complet_execute.ipynb` et les fichiers JSON/CSV/résumé de la campagne complète ont conservé leurs empreintes SHA-256.
- Aucun entraînement ni benchmark Android n'a été lancé.
