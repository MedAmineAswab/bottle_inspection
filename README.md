# bottle-inspection : détection de défauts sur bouteilles

Application d'inspection visuelle : l'utilisateur dépose la photo d'une bouteille (même type de prise de vue que la catégorie `bottle` du jeu MVTec AD) et obtient en retour :

- le **pourcentage de défaut**, s'il y en a un ;
- le **type de défaut** ;
- le **masque du défaut**, superposé à l'image.

Projet réalisé en trinôme. Il reprend la démarche du projet fil rouge `sentiment-app` (cadrage, environnement, dépôt Git, tests), appliquée à un cas de vision par ordinateur.

## État d'avancement

| Étape | Contenu | Statut |
| --- | --- | --- |
| TP1 | Environnement Python 3.11, structure du dépôt, fiches de cadrage, dépôt GitHub | en cours (fiches à rédiger) |
| Suite | Modèle de détection, API, interface | à venir |

## Architecture visée

```text
photo de bouteille --> interface Streamlit --> API FastAPI --> modèle de détection
                                                                  |
        % de défaut + type + masque superposé  <------------------+
```

L'interface ne charge jamais le modèle : elle passe par l'API, qui est le seul point d'accès au modèle.

## Démarrage rapide

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py    # diagnostic : versions, dossiers, Git, fiches
python -m pytest -q
```

Tant que les fiches de cadrage ne sont pas remplies et que le dépôt Git n'est pas initialisé, le diagnostic signale des erreurs et des avertissements : c'est attendu.

## Structure

```text
bottle-inspection/
├── README.md
├── requirements.txt      # dépendances du projet
├── .gitignore, .env.example, pytest.ini, Makefile
├── .github/              # intégration continue
├── data/                 # images (jamais dans Git)
├── models/               # modèles entraînés (jamais dans Git)
├── app/                  # API FastAPI (à venir)
├── ui/                   # interface Streamlit (à venir)
├── tests/                # pytest
├── scripts/              # setup, diagnostic, création de fiche
└── docs/cadrage/         # fiches de cadrage (cas1 à cas3)
```

## Points de cadrage à trancher

- **Pourcentage de défaut** : surface du masque rapportée à la bouteille, ou score d'anomalie normalisé.
- **Type de défaut** : un modèle de détection non supervisé donne un score et un masque, pas une classe ; la méthode de classification reste à choisir

## Membres du trinôme

| Rôle | Nom | Identifiant GitHub | Travail de la semaine 1 |
| --- | --- | --- | --- |
| Membre A | [ASWAB MOHAMED AMINE] | [@MedAmineAswab] | |
| Membre B | [MOUSSAOUI REDA] | [@MOUSSOAUIREDA] | |
| Membre C | [AMMAL MEHDI] | [@mehdi13304] | |
