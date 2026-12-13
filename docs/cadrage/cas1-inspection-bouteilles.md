# Fiche de cadrage : Inspection de bouteilles par détection d'anomalies

## Besoin en une phrase (obligatoire)

Détecter automatiquement, sur la photo d'une bouteille, la présence d'un défaut et afficher son pourcentage d'anomalie, son type et son masque superposé à l'image.

## Utilisateur final (obligatoire)

Trois profils : l'opérateur de contrôle qualité en ligne d'embouteillage, l'ingénieur qualité qui analyse les rebuts, et l'étudiant ou l'enseignant qui utilise l'outil en démonstration académique. Tous déposent une photo dans l'interface et lisent le résultat.

## Approche retenue (obligatoire)

- [ ] Règles métier
- [x] Machine learning
- [ ] RAG
- [ ] Modèle génératif seul

## Justification (obligatoire)

(a) Le jeu MVTec AD (catégorie bottle) fournit à l'entraînement uniquement des images saines : il n'existe pas de grand volume de défauts étiquetés, ce qui oriente vers la détection d'anomalies (PatchCore) plutôt que vers un classifieur supervisé. (c) Une inférence locale coûte très peu par image, contrairement à un modèle génératif appelé à chaque requête. (d) Un défaut non détecté peut laisser partir une bouteille cassée ou contaminée, donc la sortie doit montrer le masque pour que l'humain vérifie.

## Données nécessaires et leur origine (obligatoire)

Images de la catégorie bottle du jeu public MVTec AD : images saines pour l'entraînement, images saines et défectueuses avec masques de référence pour l'évaluation. Aucune donnée personnelle n'est utilisée ; la licence de MVTec AD limite l'usage à des fins non commerciales.

## Métrique de succès et seuil d'acceptation (obligatoire)

AUROC au niveau de l'image d'au moins 0,98 et AUROC au niveau du pixel d'au moins 0,95 sur le jeu de test de la catégorie bottle, avec un rappel d'au moins 0,95 sur les images défectueuses au seuil de décision retenu. Les seuils seront ajustés après la première mesure sur le notebook d'entraînement.

## Conséquence d'une erreur et validation humaine prévue (obligatoire)

Un faux négatif laisse passer une bouteille défectueuse, ce qui est le cas grave ; un faux positif provoque un contrôle ou un rebut inutile. Le système ne rejette jamais automatiquement : l'opérateur voit le pourcentage d'anomalie et le masque, puis décide lui-même, et les cas proches du seuil sont signalés pour revue humaine.

## Risques éthiques ou de confidentialité (obligatoire)

Pas de donnée personnelle, mais deux risques : la licence non commerciale de MVTec AD interdit un usage industriel réel sans autre jeu de données, et des photos prises hors des conditions de MVTec AD (éclairage, fond, angle) peuvent dégrader la fiabilité. Le pourcentage d'anomalie est un score du modèle, pas une probabilité calibrée, et l'interface doit le dire clairement.

## Approche écartée et pourquoi (facultatif)

Règles métier par traitement d'image classique (seuillage, contours) : fragiles aux variations d'éclairage et incapables de localiser proprement des défauts variés. Classifieur supervisé de défauts : trop peu d'images défectueuses étiquetées.

## Point ouvert

Le type de défaut (broken_large, broken_small, contamination) n'est pas encore décidé : PatchCore fournit un score et un masque, mais pas de classe. La méthode (classifieur sur la zone détectée ou règle sur la taille et la forme du masque) sera tranchée au TP2.