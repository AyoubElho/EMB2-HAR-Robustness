# Résultats pilotes — vérification technique uniquement

Ces essais ont servi à vérifier la chaîne. Ils ne remplacent pas le LOSO complet sur 30 sujets et ne permettent pas de conclure à une amélioration de robustesse. Le protocole devra être figé avant la campagne principale.

## Données

10 299 fenêtres de 128 × 6, 30 sujets, six classes, aucune valeur manquante ni fenêtre strictement identique détectée. L’absence de doublons exacts n’exclut pas la ressemblance due au chevauchement des fenêtres.

## Baselines

Trois sujets (1, 2, 3), trois graines (11, 22, 33), validation par sujets séparés. Le F1 macro a été moyenné sur les graines par sujet ; le tableau présente la moyenne et l’écart-type de ces trois moyennes par sujet.

| Modèle | Rotation | F1 macro moyen ± écart-type entre sujets |
|---|---:|---:|
| Régression logistique | 0° | 0,927 ± 0,066 |
| Régression logistique | 90° | 0,164 ± 0,012 |
| Forêt aléatoire | 0° | 0,821 ± 0,170 |
| Forêt aléatoire | 90° | 0,174 ± 0,025 |

Ces résultats exploratoires suggèrent une sensibilité à la rotation autour de Z dans ce petit sous-ensemble. Ils ne caractérisent ni les autres orientations ni un déplacement réel du capteur.

## Export

Un CNN entraîné une époque sur un pli fixé a été exporté en TFLite flottant et INT8. Sur les 347 fenêtres du sujet tenu à l’écart, les deux variantes ont produit les mêmes classes que Keras. La taille des fichiers était de 70 592 octets en flottant et 27 264 octets en INT8. Ce test valide uniquement le fonctionnement de la conversion sur ce pilote ; il ne démontre ni la qualité générale du modèle ni sa latence sur téléphone.

Les fichiers bruts se trouvent dans `experiments/results/pilote_baselines_3_graines` et `artifacts/pilote_export_v2`.
