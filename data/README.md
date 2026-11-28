# Données UCI HAR

Le programme utilise par défaut `../../UCI HAR Dataset` depuis le présent dossier (ou `../UCI HAR Dataset` depuis la racine du projet). Les fenêtres de `train` et `test` d’origine sont réunies, puis redécoupées par sujet ; ce n’est pas une séparation aléatoire des fenêtres.

Source officielle : https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Télécharger et décompresser le jeu sur la machine si nécessaire. Le dossier fourni contient son propre README : consulter ses conditions avant redistribution ou utilisation commerciale. Citer Anguita et al., *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.

Le téléchargement reproductible utilise `python -m src.download_data` depuis la racine du projet, puis `--data 'data/raw/UCI HAR Dataset'` pour les autres commandes. La page UCI indique CC BY 4.0, tandis que le README historique inclus dans l’archive mentionne une restriction commerciale ; ces indications divergent et doivent être vérifiées auprès des détenteurs des droits avant un usage commercial.

Les signaux inertiels sont déjà filtrés et segmentés en fenêtres de 128 échantillons avec recouvrement de 50 %. Nous lisons total_acc en g et body_gyro en rad/s. Les statistiques de normalisation du modèle sont calculées uniquement sur les sujets d’entraînement de chaque pli.

## Données complémentaires PAMAP2

L'étude de positions utilise [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) (Reiss, 2012 ; licence CC BY 4.0 selon UCI), distinct d'UCI-HAR. Télécharger l'archive officielle, extraire l'archive interne `PAMAP2_Dataset.zip`, puis placer son dossier `Protocol` sous `data/raw/PAMAP2_Dataset/Protocol/`. L'archive téléchargée le 28 novembre 2026 avait pour SHA-256 `76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352`. Les données brutes sont exclues de Git ; le fichier de configuration de chaque expérience conserve les empreintes SHA-256 des fichiers effectivement utilisés. Voir [le protocole](../reports/protocole_positions_pamap2.md) et le [README principal](../README.md).
