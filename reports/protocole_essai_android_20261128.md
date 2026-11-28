# Protocole exploratoire — activités et placements Android

Protocole établi le 28 novembre 2026 avant la nouvelle collecte, avec la participation volontaire de l'utilisateur. Il s'agit d'un essai de faisabilité sur **une personne**, pas d'une évaluation de généralisation à des personnes inconnues. Le numéro de sujet dans UCI-HAR n'est pas connu ; aucun rapprochement avec ce jeu n'est supposé.

Utiliser le modèle INT8 et l'application debug existants, sans réglage sur les résultats. Pour chacun des deux placements « Taille » et « Poche », sélectionner successivement les six activités proposées par l'application : marche, montée d'escaliers, descente d'escaliers, assis, debout et allongé. Lancer puis arrêter un essai distinct d'environ 15 à 20 secondes pour chaque condition, en conservant la même activité pendant l'essai. Ne pas attribuer d'étiquette aux transitions.

Le journal CSV existe déjà : conserver son contenu et identifier les nouvelles lignes par l'octet de départ relevé avant la collecte, **4 771 octets**, sans effacer les anciennes données. Enregistrer localement les nouvelles lignes, le modèle et le protocole ; ne pas conserver le nom du participant. Noter les conditions non réalisées et ne pas fabriquer de mesures manquantes.

Résumer par placement : nombre de fenêtres, matrice de confusion et F1 macro sur les six classes si toutes les activités ont été effectuées ; présenter également l'exactitude et les effectifs par classe. Les fenêtres se chevauchent : elles ne sont pas indépendantes et ne représentent pas plusieurs sujets. Ce protocole ne définit pas de seuil d'acceptabilité et n'autorise pas une conclusion de généralisation ou de causalité sur le changement de position. Le filtrage et la synchronisation Android diffèrent du prétraitement UCI.
