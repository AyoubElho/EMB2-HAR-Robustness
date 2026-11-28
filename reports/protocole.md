# Protocole expérimental EMB-2 — version initiale

## Question et hypothèses

Sur UCI-HAR, comparer un CNN 1D sans augmentation et avec rotations, puis bruit et scaling, lorsqu’il prédit des sujets inconnus et que leur orientation est artificiellement modifiée. H1 : la rotation ciblée réduit la chute de F1 macro sous rotation. H2 : son effet sur F1 sans rotation est mesuré, non présumé. Les deux hypothèses peuvent être infirmées.

## Protocole

- Dataset : total_acc XYZ en g et body_gyro XYZ en rad/s, fenêtres déjà filtrées de 128 points à 50 Hz, étiquettes d’origine ; train et test UCI réunis pour former les plis par sujet.
- LOSO externe : un sujet de test, les autres sujets répartis entre entraînement et validation par sujet avec la graine de l’expérience. Enregistrer la configuration avant le lancement, et ne pas choisir les hyperparamètres ou une stratégie à partir des scores des sujets de test.
- Au moins trois graines : 11, 22, 33. Rapporter les scores par sujet et par graine, la variabilité entre graines et entre sujets séparément. Les 30 sujets n’étant pas des répliques indépendantes des graines, ne pas présenter les 90 scores comme 90 sujets.
- Normalisation ajustée uniquement sur les fenêtres d’entraînement ; augmentation appliquée uniquement à l’entraînement avant normalisation. Validation sans augmentation. Pour une comparaison juste, les conditions augmentées concatènent les fenêtres originales et transformées ; elles effectuent donc davantage de mises à jour par époque. Contrôler ce budget ou le signaler lors de l’interprétation.
- Modèles de référence : régression logistique et forêt aléatoire sur moyenne, écart-type, minimum, maximum et RMS par canal. CNN : blocs Conv1D et pooling global ; arrêt anticipé sur la perte de validation.
- Ablations CNN prédéfinies : aucune ; bruit ; scaling ; rotation ; bruit + scaling ; bruit + scaling + rotation. Rotation rigide autour de Z partagée par les deux capteurs, angle uniforme dans [−180°, 180°]. Bruit gaussien d’écart-type 0,01 dans les unités respectives, facteur d’amplitude uniforme dans [0,9 ; 1,1].
- Transformations supplémentaires disponibles sur demande : décalage temporel circulaire (attention à la discontinuité), petite rotation 3D rigide partagée, variation indépendante des gains par axe et variation de magnitude par capteur. Ces dernières simulent des perturbations de mesure et ne représentent pas un repositionnement réel ; elles ne font pas partie des six ablations par défaut.
- Test : signaux originaux et rotations autour de Z de 15°, 30°, 45°, 90° et 180° appliquées avant normalisation, identiquement aux deux capteurs ; comparer macro-F1 à 0° et à chaque angle. Une rotation autour d’un seul axe ne couvre pas toutes les orientations 3D.
- Métriques : précision globale, précision/rappel/F1 macro, matrices de confusion, durée d’entraînement et temps moyen de prédiction en lot par fenêtre sur l’ordinateur. Ce dernier chiffre ne remplace pas la latence individuelle sur téléphone.
- Analyse : moyenne et dispersion par sujet et graine ; pire sujet ; différences entre stratégies sur les mêmes sujets ; erreurs par classe ; limites. Les données UCI proviennent d’un téléphone à la taille : les rotations ne simulent pas fidèlement un sac ou une main.

## Étapes encore nécessaires

1. Geler les versions et options, puis exécuter tous les sujets, les trois graines et les six conditions CNN.
2. Analyser les résultats réels et les erreurs, puis produire des figures et un article sourcé.
3. Définir une validation indépendante pour le modèle final, exporter en TFLite/INT8, mesurer fidélité et latence sur appareil.
4. Vérifier la correspondance des unités, des axes, du filtrage, de la fréquence et du fenêtrage entre UCI et Android. Le filtrage UCI n’est pas automatiquement reproduit par une simple lecture de capteur Android.
5. Évaluer les positions réelles avec consentement et un protocole séparé ; ne pas extrapoler les rotations simulées.
