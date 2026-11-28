# Application Android EMB-2

## Aperçu dans un navigateur

Une version web locale permet de tester le vrai modèle INT8 avec des fenêtres UCI-HAR préenregistrées du sujet de test 1. Elle ne lit pas les capteurs du téléphone. Depuis la racine du projet :

```bash
cd flutter_app
flutter pub get
flutter build web --release
cd ..
python -m src.web_server
```

Ouvrir `http://127.0.0.1:8765/`. Le serveur écoute uniquement sur la machine locale. Il accepte `--data`, `--artifacts` et `--port` ; les fichiers de modèle et de normalisation doivent provenir du même export. Arrêter le serveur avec `Ctrl+C`.

Prototype de recherche : accélération totale (m/s² convertie en g) et gyroscope (rad/s), échantillonnage demandé à 50 Hz, fenêtres de 128 mesures et pas de 64, normalisation depuis le JSON exporté et inférence TFLite INT8. L’interface permet de sélectionner la position et l’activité de référence avant chaque essai ; les prédictions et la latence sont stockées dans un CSV privé de l’application.

**Le modèle joint a été entraîné sur un seul pli prédéfini (19 époques avant arrêt anticipé, maximum 30). Les données Android brutes n’ont pas le même préfiltrage que les fenêtres UCI. La cadence est approximée par une minuterie, les capteurs sont appariés avec les dernières valeurs reçues, sans synchronisation matérielle exacte. Ces différences, les performances et la latence doivent être validées sur téléphone avant d’interpréter les prédictions.**

## Exécution

Avec un SDK Flutter compatible, le SDK Android et un appareil Android (API 26 ou plus) :

```bash
flutter pub get
flutter analyze
flutter test
flutter run
```

Sur la machine utilisée ici, les tests Flutter ont réussi et un APK de débogage a été compilé, installé et lancé sur un téléphone Android 16. Le SDK a été installé sous `~/.cache/emb2-android-sdk` ; avec cette configuration, lancer la compilation depuis `flutter_app/` :

```bash
ANDROID_HOME="$HOME/.cache/emb2-android-sdk" ANDROID_SDK_ROOT="$HOME/.cache/emb2-android-sdk" flutter build apk --debug --target-platform android-arm64
```

Une première vérification a confirmé que le modèle produit des prédictions sur le téléphone. Cela ne constitue pas une évaluation scientifique des performances ou des différents placements.

Autoriser le débogage USB sur l’appareil. S’il manque un capteur, l’application affiche une erreur. Les capteurs sont arrêtés quand l’application passe en arrière-plan. Les données restent sur l’appareil ; pour récupérer le CSV d’une version de débogage, utiliser `adb shell run-as <applicationId> cat app_flutter/essais_har.csv > essais_har.csv` après vérification du chemin indiqué à l’écran.

Pour remplacer le pilote, exécuter `python -m src.export_tflite ...`, puis copier ensemble `har_model_int8.tflite`, `har_model.tflite`, `preprocessing_config.json` et `labels.json` issus du même export dans `assets/`. Le code mobile quantifie les valeurs standardisées avec l’échelle et le zéro du tenseur d’entrée et déquantifie les scores de sortie. La version flottante reste disponible pour comparaison, mais l’interface utilise INT8.

## Essais réels

Avec consentement, noter pour chaque personne l’activité et le placement (taille, poche, main, sac), effectuer plusieurs répétitions et conserver séparément l’identité pseudonymisée et les conditions. Mesurer taux d’erreur, latence et taux de fenêtres manquantes par condition. Ne pas entraîner ou régler le modèle sur les personnes réservées à l’évaluation finale. Le CSV seul ne contient pas les signaux bruts ni de pseudonyme : organiser ces métadonnées séparément.

## Benchmark Android reproductible

Le bouton **Benchmark Android : latence et mémoire** lance 50 inférences de préchauffage puis 500 appels `invoke()` chronométrés sur une fenêtre synthétique constante. Il enregistre les durées individuelles, moyenne, médiane et p95, ainsi que la mémoire PSS échantillonnée toutes les dix itérations et le pic RSS du processus depuis son démarrage. L'entrée est synthétique : ce test ne mesure pas la qualité de classification. La latence `invoke()` exclut le prétraitement et les E/S ; la mémoire de référence est mesurée après chargement du modèle et le pic PSS réellement atteint peut dépasser le maximum échantillonné.

Le fichier JSON privé dont le chemin est affiché contient aussi les informations Android, le SoC, la RAM totale, la version native TFLite et l'empreinte SHA-256 du modèle. Avec une version de débogage et un appareil autorisé :

```bash
adb shell run-as org.enset.emb2.emb2_har ls app_flutter
adb exec-out run-as org.enset.emb2.emb2_har cat app_flutter/benchmark_NOM.json > benchmark_android.json
```

Remplacer `benchmark_NOM.json` par le nom affiché. Répéter les sessions et consigner les conditions et les seuils fixés à l'avance selon `../reports/android_benchmark_protocol.md`. Trois sessions préliminaires sur un téléphone sont décrites dans `../reports/EMB2_benchmark_android.md` ; leur acceptabilité n'est pas établie en l'absence de seuils préalables.
