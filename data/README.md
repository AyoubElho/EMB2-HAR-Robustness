# Données UCI HAR

Le programme utilise par défaut `../../UCI HAR Dataset` depuis le présent dossier (ou `../UCI HAR Dataset` depuis la racine du projet). Les fenêtres de `train` et `test` d’origine sont réunies, puis redécoupées par sujet ; ce n’est pas une séparation aléatoire des fenêtres.

Source officielle : https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Télécharger et décompresser le jeu sur la machine si nécessaire. Le dossier fourni contient son propre README : consulter ses conditions avant redistribution ou utilisation commerciale. Citer Anguita et al., *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.

Le téléchargement reproductible utilise `python -m src.download_data` depuis la racine du projet, puis `--data 'data/raw/UCI HAR Dataset'` pour les autres commandes. La page UCI indique CC BY 4.0, tandis que le README historique inclus dans l’archive mentionne une restriction commerciale ; ces indications divergent et doivent être vérifiées auprès des détenteurs des droits avant un usage commercial.

Les signaux inertiels sont déjà filtrés et segmentés en fenêtres de 128 échantillons avec recouvrement de 50 %. Nous lisons total_acc en g et body_gyro en rad/s. Les statistiques de normalisation du modèle sont calculées uniquement sur les sujets d’entraînement de chaque pli.
