# EMB-2 — Rapport d’étape expérimental

Ce document décrit les travaux réellement exécutés. Il ne constitue pas encore l’article scientifique final : l’étude CNN complète et les mesures sur appareil restent à faire.

## Question et protocole

Dans quelle mesure un modèle HAR généralise-t-il à des sujets inconnus et à une réorientation du capteur, et l’augmentation par rotation réduit-elle l’écart ? Nous utilisons le jeu [UCI-HAR officiel](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), avec 10 299 fenêtres de 128 × 6, 30 personnes et six activités. Les signaux sont préfiltrés par les auteurs du jeu ; l’accélération totale est en g et la vitesse angulaire en rad/s.

Chaque pli réserve entièrement un sujet au test et répartit les autres sujets entre entraînement et validation. La normalisation est ajustée uniquement sur l’entraînement. Les rotations rigides autour de Z sont appliquées avant normalisation aux deux capteurs. Les métriques sont calculées par sujet puis moyennées sur les graines ; l’écart-type ci-dessous est celui des moyennes des sujets. Les fenêtres se chevauchent et ne sont pas indépendantes.

## Baselines : LOSO sur 30 sujets et trois graines

Régression logistique et forêt aléatoire utilisent moyenne, écart-type, minimum, maximum et RMS de chaque canal. La régression logistique est standardisée dans un pipeline appris uniquement sur l’entraînement.

| Modèle | F1 macro à 0° | F1 macro à 90° | Pire / meilleur sujet à 0° |
|---|---:|---:|---:|
| Régression logistique | 0.850 ± 0.094 | 0.154 ± 0.018 | 10 / 15 |
| Forêt aléatoire | 0.826 ± 0.100 | 0.100 ± 0.067 | 2 / 11 |

L’expérience révèle une forte sensibilité à une rotation synthétique de 90° pour ces modèles. Les courbes complètes, matrices de confusion, scores par sujet et graines et temps mesurés sur l’ordinateur figurent dans les résultats bruts. Cette expérience ne mesure pas un changement réel de poche, main ou sac.

## CNN et ablations : pilote exploratoire

Le pilote compare six stratégies sur les sujets 1, 2 et 3, trois graines et cinq époques au maximum. Il ne remplace pas les 30 sujets du LOSO complet ; ses résultats ne doivent pas être présentés comme une preuve généralisable. Les conditions augmentées doublent le nombre de fenêtres d’entraînement par époque : budget de calcul et augmentation sont donc confondus, ce qui limite l’interprétation causale.

| Augmentation | F1 macro à 0° | F1 macro à 90° |
|---|---:|---:|
| Aucune | 0.946 ± 0.067 | 0.081 ± 0.022 |
| Bruit | 0.951 ± 0.070 | 0.097 ± 0.031 |
| Scaling | 0.949 ± 0.072 | 0.097 ± 0.017 |
| Rotation | 0.932 ± 0.050 | 0.693 ± 0.046 |
| Bruit + scaling | 0.949 ± 0.073 | 0.100 ± 0.020 |
| Bruit + scaling + rotation | 0.932 ± 0.049 | 0.698 ± 0.057 |

Ces valeurs descriptives ne constituent pas un test de significativité. Refaire les six conditions sur tous les sujets et les trois graines, en contrôlant le budget de mises à jour, avant de conclure.

## Export et quantification

Un CNN avec augmentation par rotation a été entraîné sur un pli fixé d’avance : sujet 1 réservé au test, graine 11, arrêt anticipé après 19 époques sur un maximum de 30. Les 347 fenêtres du sujet test n’ont servi ni à la normalisation, ni à l’arrêt anticipé, ni à la calibration INT8. Le modèle de ce pli ne représente pas une sélection du meilleur résultat LOSO.

- À 0° : F1 Keras = 0.997, F1 INT8 = 0.997, accord des classes = 100.0% (n = 347).
- À 90° : F1 Keras = 0.761, F1 INT8 = 0.797, accord des classes = 95.4% (n = 347).

Les fichiers TFLite flottant et INT8 pèsent respectivement 70,592 et 27,264 octets. Sur cet ordinateur, le temps moyen incluant les échanges avec l’interpréteur était de 0.250 ms en flottant et 1.743 ms en INT8 ; ces mesures dépendent du matériel et ne sont pas des latences Android. La compression n’a pas accéléré cette mesure sur cet ordinateur.

## Application et limites

Le prototype Flutter acquiert les capteurs, normalise les fenêtres et appelle le modèle INT8 ; les tests d’interface, de fenêtrage et d’encodage INT8 passent. La compilation APK a échoué car les composants Android SDK/NDK nécessaires ne sont pas installés et la licence NDK n’est pas acceptée. Aucun appareil Android n’était connecté : ni la latence mobile, ni l’inférence sur téléphone, ni les placements réels n’ont été mesurés.

**Mise à jour ultérieure :** le SDK a ensuite été installé, l’APK de débogage compilé et lancé sur un téléphone Android 16. L’application a produit plusieurs prédictions ; une mesure affichée était de 3,7 ms pour une inférence. Il s’agit d’un contrôle de fonctionnement isolé, sans protocole ni évaluation de précision, et non d’une mesure représentative de latence ou d’une validation des placements réels.

UCI comporte des données à la taille seulement. La rotation synthétique autour d’un axe ne reproduit pas les changements mécaniques et physiques d’un déplacement de capteur. L’acquisition Android utilise une minuterie et les dernières mesures disponibles, et ne reproduit pas exactement les filtres utilisés par UCI. Les performances sous 90° et l’accord entre formats concernent un seul sujet dans le test d’export ; ils ne justifient aucune généralisation.

## Reproduction et suite

- Consulter `README.md` et `reports/protocole.md` pour les commandes, les paramètres, l’environnement et la reprise d’exécution.
- Relancer le CNN sur 30 sujets × 3 graines × 6 stratégies, comparer les sujets appariés et contrôler le budget de calcul.
- Évaluer la quantification et les paramètres du pipeline sur un jeu indépendant, puis compiler et tester sur Android.
- Recueillir avec consentement des essais distincts en position taille, poche, main et sac, avec vérités terrain et sujets non vus.
- Préparer l’article scientifique, l’état de l’art demandé par les directives et la présentation à partir des résultats obtenus.

Source des données : Reyes-Ortiz et al., *Human Activity Recognition Using Smartphones*, UCI Machine Learning Repository, DOI 10.24432/C54S4K ; Anguita et al., *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.
