# Bottle Inspection -- QualiGlass AI

**Automated Visual Quality Inspection for Bottles using Deep Learning**

QualiGlass AI est une application d'inspection visuelle automatisée
permettant d'analyser des images de bouteilles afin de détecter et
d'identifier d'éventuels défauts à l'aide de **PatchCore**, une méthode
de détection d'anomalies basée sur le Deep Learning.

L'utilisateur importe une image de bouteille et reçoit un résultat
d'analyse comprenant :

-   **Statut** : `normal` ou `défectueuse`.
-   **Type de défaut** : `good`, `contamination`, `broken_large` ou
    `broken_small`.
-   **Score d'anomalie** : estimation du niveau d'anomalie détecté.
-   **Masque du défaut** : localisation des zones anormales sur l'image.
-   **Image superposée** : visualisation du masque sur l'image originale
    lorsque la bouteille est défectueuse.

Le projet utilise la catégorie `bottle` du dataset **MVTec AD**.

------------------------------------------------------------------------

## Fonctionnalités

-   Importation et analyse d'images de bouteilles.
-   Détection automatique des anomalies à l'aide de PatchCore.
-   Identification de la catégorie du défaut.
-   Détermination du statut de la bouteille : `normal` ou `défectueuse`.
-   Génération et affichage du masque des anomalies.
-   Visualisation de l'image originale et de l'image avec le masque
    superposé.
-   Communication entre l'interface utilisateur et le modèle via une API
    REST.

### Résultats de l'inspection

  Type de défaut    Statut          Masque et superposition
  ----------------- --------------- -------------------------
  `good`            `normal`        Non requis
  `contamination`   `défectueuse`   Fournis
  `broken_large`    `défectueuse`   Fournis
  `broken_small`    `défectueuse`   Fournis

------------------------------------------------------------------------

## Approche de Deep Learning : PatchCore

PatchCore est une méthode de détection d'anomalies qui apprend les
caractéristiques visuelles des images normales, puis détecte les écarts
observés sur les images analysées.

Dans ce projet, le modèle est entraîné à partir des images de bouteilles
conformes. Lors de l'inférence, il compare les caractéristiques de
l'image à celles mémorisées pendant l'entraînement afin d'estimer le
caractère anormal de chaque région.

Principales étapes :

1.  Extraction des caractéristiques visuelles à l'aide d'un **ResNet50**
    pré-entraîné sur ImageNet.
2.  Extraction des représentations intermédiaires depuis les couches
    `layer2` et `layer3`.
3.  Construction d'une mémoire de caractéristiques (*Memory Bank*).
4.  Réduction de la mémoire à l'aide du **Greedy Coreset Sampling**.
5.  Calcul des distances entre les caractéristiques de l'image analysée
    et celles de la mémoire.
6.  Génération d'une carte d'anomalies (*Anomaly Map*).
7.  Production d'un score d'anomalie et localisation des zones suspectes
    à l'aide d'un masque.

------------------------------------------------------------------------

## Architecture du projet

L'application repose sur une architecture modulaire séparant l'interface
utilisateur, l'API, les composants de traitement et les modèles
d'intelligence artificielle.

``` text
                  Utilisateur
                       |
                       v
              Interface Streamlit
                       |
                       | Image de bouteille
                       v
                   API FastAPI
                       |
                       v
              Prétraitement image
                       |
                       v
                Modèle PatchCore
                       |
                       v
              Analyse et détection
                       |
                       v
                 Résultats JSON
                       |
                       v
              Interface Streamlit
                       |
                       v
          Affichage des résultats :
          - Statut : normal / défectueuse
          - Type de défaut
          - Score d'anomalie
          - Masque du défaut
          - Image avec masque superposé
```

L'interface Streamlit ne charge pas directement le modèle. Toutes les
requêtes d'analyse passent par l'API FastAPI, qui assure le
prétraitement, l'exécution de l'inférence et le retour des résultats.

------------------------------------------------------------------------

## Technologies utilisées

  Catégorie               Technologies
  ----------------------- ----------------------
  Langage                 Python 3.11
  Deep Learning           PyTorch, Torchvision
  Anomaly Detection       PatchCore
  Backbone                ResNet50
  Computer Vision         OpenCV, Pillow
  API                     FastAPI, Uvicorn
  Interface utilisateur   Streamlit
  Tests                   Pytest
  Conteneurisation        Docker
  CI/CD                   GitHub Actions
  Dataset                 MVTec AD

------------------------------------------------------------------------

## Dataset

Le projet utilise la catégorie `bottle` du dataset **MVTec Anomaly
Detection (MVTec AD)**.

Le dataset contient des images de bouteilles normales et défectueuses.
Les catégories étudiées sont :

  Catégorie         Description
  ----------------- ----------------------------------
  `good`            Bouteille sans défaut
  `contamination`   Présence de contamination
  `broken_large`    Défaut de casse important
  `broken_small`    Défaut de casse de petite taille

Les masques de segmentation fournis par le dataset permettent d'évaluer
la capacité du modèle à localiser précisément les anomalies au niveau
des pixels.

**Source du dataset :** [MVTec AD -- Anomaly Detection
Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

------------------------------------------------------------------------

## Installation et démarrage

### 1. Cloner le dépôt

``` bash
git clone <REPOSITORY_URL>
cd bottle_inspection
```

### 2. Créer un environnement virtuel

``` bash
python -3.11 -m venv .venv
```

Activer l'environnement :

**Windows (PowerShell) :**

``` powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS :**

``` bash
source .venv/bin/activate
```

### 3. Installer les dépendances

``` bash
pip install -r requirements.txt
```

### 4. Lancer l'API FastAPI

``` bash
uvicorn api.main:app --reload --port 8001
```

### 5. Lancer l'interface Streamlit

Dans un second terminal :

``` bash
streamlit run ui/app.py
```

L'interface sera accessible depuis le navigateur à l'adresse :

``` text
http://localhost:8501
```

La documentation interactive de l'API est disponible à :

``` text
http://localhost:8001/docs
```

------------------------------------------------------------------------

## Structure du dépôt

``` text
bottle_inspection/
├── api/                  # API FastAPI
├── ui/                   # Interface Streamlit
├── src/                  # Prétraitement, PatchCore, visualisation
├── cnn/                  # Classification des défauts et entraînement
├── models/               # Configuration et banque PatchCore
├── notebooks/            # Notebooks et travaux expérimentaux
│   ├── 01_mvtec_ad_exp.ipynb - Colab.pdf
│   └── Patch_Core_Train_Evaluation.ipynb - Colab.pdf
├── tests/                # Tests pytest
├── scripts/              # Scripts utilitaires
├── docs/
│   └── cadrage/          # Cadrage du projet
├── .github/
│   └── workflows/        # Intégration continue
└── requirements.txt      # Dépendances Python
```

Le dossier `notebooks/` regroupe les documents exportés depuis Google
Colab relatifs à l'exploration du dataset MVTec AD, ainsi qu'à
l'entraînement et à l'évaluation de PatchCore.

------------------------------------------------------------------------

## Tests

Les tests automatisés sont exécutés avec Pytest :

``` bash
python -m pytest -v
```

Ils permettent notamment de vérifier le bon fonctionnement des endpoints
de l'API et la gestion des requêtes d'inspection.

------------------------------------------------------------------------

## Membres du projet

Projet réalisé en trinôme.

  ----------------------------------------------------------------------------------------------------
  Rôle                    Nom                     GitHub
  ----------------------- ----------------------- ----------------------------------------------------
  Membre A                Mohamed Amine Aswab     [@MedAmineAswab](https://github.com/MedAmineAswab)

  Membre B                Reda Moussaoui          [@MOUSSOAUIREDA](https://github.com/MOUSSOAUIREDA)

  Membre C                Mehdi Ammal             [@mehdi13304](https://github.com/mehdi13304)
  
  ----------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

**QualiGlass AI -- Deep Learning for Automated Bottle Quality
Inspection**
