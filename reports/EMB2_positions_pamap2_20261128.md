# Étude complémentaire des positions — PAMAP2

Cette expérience examine le transfert entre des capteurs corporels à partir du [jeu PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring). Elle utilise huit sujets admissibles, les graines 11, 22 et 33 et six activités. Le sujet 109 ne possède aucune fenêtre valide des six activités retenues et a été exclu selon le critère de disponibilité défini dans le [protocole](protocole_positions_pamap2.md). Les 24 plis sujet-graine ont été terminés ; la personne de test est absente de l'entraînement et de la validation.

Les modèles sont entraînés avec les signaux de l'IMU de **poitrine**, puis testés sur les IMU de poitrine, de poignet et de cheville du même sujet inconnu. Dans chaque cellule du tableau, les trois graines sont d'abord moyennées pour chaque sujet ; la valeur indiquée est ensuite la moyenne ± l'écart-type entre les huit sujets.

| Modèle et augmentation | Poitrine | Poignet | Cheville |
|---|---:|---:|---:|
| Régression logistique | 0,695 ± 0,116 | 0,209 ± 0,082 | 0,167 ± 0,049 |
| CNN sans augmentation | 0,657 ± 0,143 | 0,204 ± 0,064 | 0,102 ± 0,046 |
| CNN avec augmentation par rotation | 0,612 ± 0,118 | 0,319 ± 0,077 | 0,236 ± 0,034 |

Dans cette expérience, l'augmentation par rotation améliore le F1 moyen du CNN d'environ **0,115 au poignet** et **0,135 à la cheville** par rapport au CNN sans augmentation. Le F1 sur la poitrine baisse d'environ 0,045. Les écarts entre les positions et la poitrine restent importants ; la rotation ne les supprime pas. La régression logistique est également rapportée comme baseline, sans supposer que le CNN doit être meilleur.

Ces résultats sont **exploratoires** : huit sujets, un seul jeu de données, des activités encadrées et des capteurs différents portés simultanément. Ils évaluent des changements de position corporelle réels entre IMU ; ils ne simulent pas le déplacement du même smartphone et ne démontrent pas ses performances en poche ou sur Android. Les fenêtres se chevauchent et ne sont pas des sujets indépendants. Aucun test de significativité ou seuil d'acceptabilité n'a été défini pour cette étude.

Les [configurations et empreintes](../experiments/results/pamap2_positions_20261128/config.json), [résultats par pli](../experiments/results/pamap2_positions_20261128/results.json) et [résumé par sujet](../experiments/results/pamap2_positions_20261128/summary.json) sont archivés. Les matrices de confusion sont contrôlées par `tests/test_pamap2_results.py`. Les poids entraînés de cette campagne ne sont pas archivés ; une nouvelle exécution est nécessaire pour les recréer.
