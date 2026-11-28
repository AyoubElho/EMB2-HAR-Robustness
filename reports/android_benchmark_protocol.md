# Protocole proposé — latence et mémoire Android pour EMB-2

**État : trois sessions exploratoires exécutées sur un téléphone, validation d'acceptabilité incomplète.** Les mesures sont détaillées dans [EMB2_benchmark_android.md](EMB2_benchmark_android.md) ; aucun seuil n'avait été communiqué ou documenté avant ces sessions. La valeur historique isolée de 3,7 ms ne constitue pas une distribution. `experiments/results/benchmark_deploiement/benchmark.json` concerne l'ordinateur hôte.

## 1. Préparer et figer les critères

Avant toute mesure, enregistrer la date, le responsable, les seuils numériques d'acceptation et la méthode de comparaison. Sans seuils arrêtés au préalable, aucune conclusion « acceptable » ne peut être tirée.

| Critère à définir avant l'essai | Seuil numérique à renseigner | Mesure associée |
|---|---|---|
| Latence d'inférence | ≤ ____ ms pour la moyenne ; ≤ ____ ms pour le p95 | Périmètre de chronométrage défini ci-dessous |
| Mémoire de l'application | Pic ≤ ____ MiB ; augmentation éventuellement ≤ ____ MiB | Mémoire du processus Android, méthode à préciser |
| Qualité de classification | F1 macro ≥ ____ et écart maximal INT8–float ≤ ____ | Données étiquetées indépendantes |
| Couverture | Au moins ____ personnes et ____ répétitions par placement | Plan d'échantillonnage |

Ces champs sont volontairement vides : aucun objectif produit ni seuil de performance n'a été fourni. Les renseigner et conserver la version datée **avant** la collecte.

## 2. Fiche d'essai à archiver

- Modèle exact du téléphone, fabricant, version et niveau de correctif Android ; processeur/SoC, nombre de cœurs et mémoire RAM totale.
- Version de Flutter, de `tflite_flutter` et du moteur TensorFlow Lite/LiteRT effectivement embarqué ; version de l'application, type de build, options de compilation, nombre de threads et délégué CPU/GPU/NNAPI.
- Format float32 ou INT8, chemin et empreinte SHA-256 du modèle, taille du fichier, forme d'entrée/sortie, quantification, et empreintes de la configuration de normalisation et des étiquettes. Comparer les formats sur le même appareil et les mêmes fenêtres.
- Température ambiante et du téléphone si disponible, charge de la batterie, alimentation, mode d'économie d'énergie, applications en arrière-plan, état thermique, orientation/placement, fréquence demandée et fréquence effectivement observée. Consigner toute interruption ou limitation thermique.

## 3. Rejeu et latence

1. Préparer des fenêtres représentatives fixes et, séparément, des fenêtres étiquetées provenant de personnes réservées au test. Vérifier les dimensions, unités, fréquence, normalisation et sorties contre le pipeline Python ; enregistrer les désaccords par format. Les fenêtres étiquetées ne doivent pas servir au réglage du modèle.
2. Le bouton de benchmark Flutter réalise désormais 50 itérations de préchauffage et 500 appels INT8 `invoke()` sur une fenêtre synthétique, avec stockage JSON et échantillonnage de la mémoire. Définir et conserver deux périmètres distincts si possible : (a) appel `invoke()` seul ; (b) quantification de l'entrée, `invoke()` et déquantification de la sortie. La normalisation et l'attente des capteurs doivent être chronométrées séparément si l'on veut la latence de bout en bout. Dans l'application actuelle, le chronomètre couvre quantification, appel et déquantification, mais commence après la normalisation.
3. Pour chaque format et configuration, effectuer **50 itérations de préchauffage**, puis **au moins 500 inférences mesurées** sur une même séquence de fenêtres. Enregistrer chaque durée en millisecondes avec un chronomètre monotone et conserver le journal brut, les erreurs et les fenêtres perdues. Ce nombre est implémenté pour l'INT8 ; trois sessions exploratoires sont archivées, sans seuil préalable documenté.
4. Répéter au moins trois sessions indépendantes, après avoir documenté l'état thermique et la charge de l'appareil. Rapporter par session le nombre d'itérations, la moyenne, la médiane et le 95e percentile (p95), ainsi que les plages entre sessions. Ne pas convertir la vitesse moyenne en lot sur ordinateur en latence Android.

## 4. Mémoire et qualité sur appareil

- Avant l'inférence, mesurer la mémoire du processus de l'application dans des conditions définies ; mesurer ensuite pendant la charge du modèle et les inférences. Utiliser Android Studio Memory Profiler ou un outil Android documenté pour enregistrer la mémoire du processus et son **pic**, avec fréquence d'échantillonnage, type de mémoire et intervalle. Des instantanés `dumpsys meminfo` peuvent documenter des valeurs à des instants précis, mais leur maximum n'est qu'un pic échantillonné et peut manquer un pic bref. Distinguer PSS/RSS/heap selon l'outil et ne pas les présenter comme la taille du modèle seul.
- Avec les essais étiquetés de sujets non vus, rapporter F1 macro, exactitude, matrice de confusion et résultats par sujet, activité et placement. Comparer le float et l'INT8 par rapport aux étiquettes ; l'accord entre modèles mesure uniquement leur concordance. Documenter le recouvrement entre fenêtres et éviter de compter les fenêtres comme des personnes indépendantes.
- Pour étudier la position, effectuer des essais physiques distincts à la taille, en poche, en main et, si pertinent, en sac, avec consentement et métadonnées. Une rotation synthétique UCI-HAR ne remplace pas ces essais.

## 5. Décision et archivage

Archiver la fiche d'essai, les seuils datés, les versions et empreintes, les journaux bruts de latence et de mémoire, les données d'évaluation et un résumé reproductible. Comparer uniquement aux seuils préalablement fixés ; signaler toute mesure manquante. Le statut H3.2 est **INCONCLUSIVE** pour les sessions archivées : aucun seuil n'a été documenté avant la collecte et l'acceptabilité n'est donc pas établie.
