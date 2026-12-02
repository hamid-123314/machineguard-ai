# MachineGuard AI — Industrial Predictive Maintenance

Contribution **étudiant 1 : Data Science et Machine Learning**, sur AI4I 2020.
Le projet classe l'état de panne courant d'une machine à partir de six attributs.
Il illustre une démarche de maintenance industrielle en contexte Industry 4.0 ;
il ne prédit ni une date de panne ni une Remaining Useful Life.

## Périmètre et état

- **Étudiant 1 terminé et vérifié** : EDA, qualité des données, preprocessing, splits communs,
  Random Forest, SVM, choix des seuils, évaluation et artefacts rechargeables.
- **Étudiant 2 à réaliser** : MLP TensorFlow/Keras et comparaison avec les baselines.
- **Étudiant 3 à réaliser** : application Streamlit utilisant les artefacts existants.

Aucun MLP ni dashboard n'est implémenté ici. Les objectifs sont de détecter les pannes rares,
quantifier les faux négatifs et fournir une base reproductible aux trois étudiants.
Les trois notebooks livrés contiennent leurs sorties d'exécution réelles, sans cellule en erreur.

## Données et attribution

[AI4I 2020 Predictive Maintenance Dataset — UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
2020, [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).
Le dataset est distribué sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Cette licence concerne les données ; elle ne vaut pas licence générale du code du dépôt.
L'article introductif de S. Matzka (2020), *Explainable Artificial Intelligence for Predictive Maintenance Applications*,
est référencé sur la fiche UCI. Le CSV original, non modifié, est inclus dans le dépôt.

Téléchargement officiel :
https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv

- 10 000 observations et 14 colonnes originales.
- Entrées, dans cet ordre : `Type`, `Air temperature [K]`, `Process temperature [K]`,
  `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
- `Type` désigne une variante de qualité L, M ou H. Températures en kelvin,
  vitesse en rpm, couple en Nm, usure en minutes.
- Cible `Machine failure` : 0 = état normal, 1 = panne courante.
- `UDI` et `Product ID` sont des identifiants exclus des prédicteurs.
- `TWF`, `HDF`, `PWF`, `OSF`, `RNF` décrivent des modes de panne : exclus pour éviter la fuite de cible.

Les données sont **synthétiques**, sans preuve de performance sur un parc industriel réel.
Le découpage aléatoire par ligne ne démontre pas la généralisation temporelle ou à de nouvelles machines.
L'EDA globale est descriptive ; les scores du test n'interviennent dans aucun réglage.
Cette étude n'est pas une expérience confirmatoire entièrement aveugle.

## Résultats de l'EDA et qualité

Le dataset contient **339 pannes (3,39 %) et 9 661 états normaux (96,61 %)**.
Prédire toujours « normal » atteint 96,61 % d'accuracy mais un recall de panne nul.
L'accuracy seule est donc insuffisante. Les graphiques de corrélation utilisent uniquement
les cinq prédicteurs numériques, sans identifiant ni indicateur de panne.

Corrélation air/process : **0.876** ; vitesse/couple : **-0.875**. Le couple médian vaut 39.9 Nm en état normal contre 53.7 Nm en panne ; l'usure médiane vaut respectivement 107.0 et 165.0 min. Ces associations descriptives ne prouvent pas de causalité. Les classes se recouvrent.

Aucune cellule manquante, aucun doublon de ligne complète, aucun UDI ni Product ID dupliqué.
Les catégories et types numériques sont contrôlés ; les valeurs numériques sont finies,
les températures, vitesses et couples sont positifs, et l'usure est non négative.
Ces contrôles ne constituent pas des limites physiques certifiées de capteurs.
**27 lignes présentent un désaccord entre `Machine failure` et le OR des cinq modes.**
La cible originale reste la référence ; ces lignes sont montrées dans les notebooks et conservées.
Aucune suppression d'outlier, panne ou observation rare ; aucune imputation ni correction silencieuse.

![Premières lignes : figure de table générée](results/figures/01_dataset_overview.png)
![Déséquilibre de classe](results/figures/02_class_distribution.png)
![Distributions numériques avec unités](results/figures/03_numeric_distributions.png)
![Corrélations des prédicteurs](results/figures/04_correlation_heatmap.png)
![Distributions selon la cible](results/figures/05_failure_comparison.png)
![Répartition et taux de panne par Type](results/figures/12_type_distribution.png)

## Méthodologie et architecture

```mermaid
flowchart LR
    A[CSV original UCI] --> B[Audit et EDA]
    B --> C[Six prédicteurs et cible]
    C --> D[Split stratifié 70 / 15 / 15]
    D --> E[Fit preprocessing sur train uniquement]
    E --> F[Arrays communs à 8 colonnes]
    F --> G[Train RF et SVM]
    G --> H[Validation : candidats et seuils]
    H --> I[Test : évaluation finale]
    E --> J[Preprocessor sauvegardé]
    H --> K[Modèles et metadata]
```

Le choix minimal est de conserver la logique dans trois notebooks pédagogiques,
avec des artefacts séparés pour permettre l'inférence et le travail d'équipe sans réentraînement.

### Split et preprocessing

Deux appels à `train_test_split`, chacun stratifié et avec `random_state=42` :
70 % train / 30 % restant, puis partage égal du restant en validation et test.
Les UDI sont sauvegardés **dans l'ordre des arrays** dans `metadata.json` ; les ensembles
sont disjoints, couvrent les 10 000 lignes et sont reproductibles.

- **train** : 7000 lignes, 6763 normales et 237 pannes.
- **val** : 1500 lignes, 1449 normales et 51 pannes.
- **test** : 1500 lignes, 1449 normales et 51 pannes.

Le `ColumnTransformer` ajuste un `StandardScaler` sur les cinq colonnes numériques du train
uniquement : soustraction de la moyenne et division par l'écart-type du train.
Le `OneHotEncoder` encode Type en trois indicatrices, dans l'ordre explicite **L, M, H**.
`handle_unknown="ignore"` produit trois zéros pour une catégorie inconnue ; l'application doit
néanmoins valider L/M/H pour détecter une faute de saisie.
L'ordre final est **cinq numériques standardisées, Type_L, Type_M, Type_H**, soit **8 features**.
Les noms exacts sont disponibles dans `feature_names.json`.

`fit_transform(X_train)` est suivi uniquement de `transform(X_val)` et `transform(X_test)`.
Les matrices denses sont en `float32`, les labels binaires en `int64`.
Moyennes, variances et nombre d'observations du scaler sont comparés au train.
Les arrays exportés sont comparés aux transformations du préprocesseur rechargé.

![Résumé du split et du preprocessing](results/figures/06_preprocessing_summary.png)

### Modèles, déséquilibre et sélection

Random Forest agrège des arbres de décision pour capturer des relations non linéaires.
SVC utilise un kernel RBF sensible aux distances : la standardisation est indispensable.
Les deux familles utilisent `class_weight="balanced"`, calculé à partir des labels du train.
Aucun SMOTE : la pondération réduit les dépendances et facilite la reproduction sur ce projet court.
La validation et le test conservent leur prévalence d'origine.

Trois candidats RF (200 arbres ; profondeur/feuille : None/1, 12/2, None/4) et
trois SVC (`C` = 0.5, 2, 10 ; `gamma="scale"`, `probability=True`) sont testés.
`random_state=42` est fixé pour chaque modèle. Les sorties et metadata conservent les six essais.
Critère principal : **Average Precision sur validation**. À égalité : recall à 0.5,
puis F1 à 0.5, puis moins de FN, puis premier candidat.

Pour chaque candidat gagnant, le seuil maximise le F1 de validation sous contrainte
de recall ≥ 0.80, objectif académique illustratif. À égalité : recall supérieur, precision
supérieure, puis seuil supérieur. Si la contrainte est impossible, repli sur le meilleur F1
sans contrainte ; ce repli est enregistré. Aucun repli n'a été nécessaire dans cette exécution.
Le modèle reste ajusté sur le train ; aucun refit sur validation ni réglage sur test.

- **random_forest** : `{"n_estimators": 200, "max_depth": null, "min_samples_leaf": 1}`, AP validation = 0.6729, seuil = 0.12500000, recall validation = 0.8039, F1 validation = 0.5942.
- **svm** : `{"C": 10.0, "gamma": "scale"}`, AP validation = 0.6798, seuil = 0.11989645, recall validation = 0.8235, F1 validation = 0.5490.

**Baseline retenue selon l'AP de validation : `svm`.**
Un éventuel classement différent sur test ne change pas cette sélection.
`probability=True` utilise une calibration interne au train de SVC ; aucune calibration
externe ni pertinence industrielle de ces probabilités n'est démontrée.

## Évaluation finale sur test

Les AUC utilisent `predict_proba(... )[:, 1]`, jamais les classes binaires.
**PR-AUC désigne ici `average_precision_score` (Average Precision/AP)**, et non une intégrale
trapézoïdale. Seules les décisions binaires appliquent les seuils issus de validation.
Le temps mesuré concerne uniquement le fit du candidat retenu, hors autres essais et preprocessing.

- **random_forest** : AP = 0.7499, ROC-AUC = 0.9780, precision = 0.3945, recall = 0.8431, F1 = 0.5375, accuracy = 0.9507. Seuil = 0.12500000. TN/FP/FN/TP = 1383/66/8/43. Entraînement du candidat retenu : 2.37 s.
- **svm** : AP = 0.6208, ROC-AUC = 0.9671, precision = 0.3306, recall = 0.7843, F1 = 0.4651, accuracy = 0.9387. Seuil = 0.11989645. TN/FP/FN/TP = 1368/81/11/40. Entraînement du candidat retenu : 3.85 s.

`random_forest` détecte 43 des 51 pannes du test et produit 66 fausses alertes. `svm` détecte 40 des 51 pannes du test et produit 81 fausses alertes. Le meilleur recall revient à `random_forest`. Les AP dépassent largement la prévalence du test ; cela reste compatible avec un benchmark synthétique structuré, sans preuve de performance terrain.

![Comparaison des métriques de test : table générée](results/figures/11_ml_comparison.png)
![Matrice de confusion Random Forest](results/figures/07_rf_confusion_matrix.png)
![Matrice de confusion SVM](results/figures/08_svm_confusion_matrix.png)
![Courbes ROC sur test](results/figures/09_roc_comparison.png)
![Courbes Precision–Recall sur test](results/figures/10_pr_comparison.png)

Ces **12 PNG à 180 DPI** proviennent des données, DataFrames et modèles effectivement exécutés.
Les tables sont des figures générées, **pas des captures d'écran** de Jupyter.

## Installation et exécution

Environnement validé : **Python 3.12 sur Windows**. Python 3.11 est compatible avec les versions
déclarées mais n'a pas été testé ici. `requirements.txt` fixe les dépendances directes, dont
NumPy, pandas, SciPy, scikit-learn et Jupyter ; il ne verrouille pas toutes les dépendances transitives.
Les versions scientifiques utilisées sont aussi enregistrées dans `metadata.json`.
TensorFlow, Streamlit et Plotly ne sont pas nécessaires à la contribution actuelle.

```powershell
git clone https://github.com/saadshr/machineguard-ai.git
cd machineguard-ai
python --version
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
jupyter notebook
```

Linux/macOS : remplacer l'activation par `source .venv/bin/activate` ; utiliser `python3`
si `python` n'est pas disponible. L'installation et l'exécution hors Windows ne sont pas testées ici.
Sélectionner le kernel de l'environnement créé ; au besoin :

```powershell
python -m ipykernel install --user --name machineguard-ai --display-name "Python (MachineGuard AI)"
```

Exécuter **Restart Kernel and Run All** dans cet ordre :

1. `notebooks/01_eda.ipynb`
2. `notebooks/02_preprocessing.ipynb`
3. `notebooks/03_machine_learning.ipynb`

Les chemins sont résolus depuis la racine ou `notebooks/`, sans chemin absolu local.
Le notebook 01 ne télécharge pas à chaque exécution : le CSV authentique est déjà versionné.
Relancer 02 régénère les metadata et splits ; il faut alors relancer 03 pour remettre modèles,
seuils et résultats en cohérence. Les temps de fit peuvent varier entre machines.

## Structure et artefacts livrés

```text
machineguard-ai/
├── data/
│   ├── raw/ai4i2020.csv
│   └── processed/dataset_splits.npz
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_machine_learning.ipynb
├── models/
│   ├── preprocessor.joblib
│   ├── random_forest.joblib
│   └── svm.joblib
├── results/
│   ├── ml_metrics.csv
│   ├── feature_names.json
│   ├── metadata.json
│   └── figures/                  # 12 PNG
├── README.md
├── requirements.txt
├── .gitattributes
└── .gitignore
```

- `ai4i2020.csv` : source originale ; empreinte SHA-256 dans metadata.
- `dataset_splits.npz` : exactement `X_train`, `X_val`, `X_test`, `y_train`, `y_val`, `y_test`.
- `preprocessor.joblib` : transformer de six entrées brutes vers huit features.
- `random_forest.joblib`, `svm.joblib` : modèles ajustés acceptant les **arrays déjà transformés**.
- `feature_names.json` : schéma d'entrée, unités via metadata, catégories et ordre de sortie.
- `metadata.json` : provenance, contrôles, versions, UDI ordonnés, essais, choix et seuils.
- `ml_metrics.csv` : résultats réels, schema stable ci-dessous.
- `figures/` : EDA, preprocessing, matrices de confusion, ROC, PR et comparaison finale.

Le fichier supplémentaire `.gitattributes` est nécessaire pour préserver exactement les octets
du CSV UCI et son SHA-256 sur Windows, Linux et macOS, indépendamment de `core.autocrlf`.
Les autres fichiers texte utilisent des fins de ligne LF ; les modèles, arrays et PNG sont binaires.

```text
model,split,threshold,accuracy,precision,recall,f1,roc_auc,pr_auc,tn,fp,fn,tp,training_seconds
```

Les noms stables sont `random_forest` et `svm`, avec `split="test"`. L'inférence se fait
sans réexécuter les notebooks. Charger uniquement des fichiers joblib de confiance et conserver
la version scikit-learn 1.8.0 : la compatibilité des fichiers pickle entre versions n'est pas garantie.

## Transmission à l'étudiant 2 — MLP

Cloner, installer l'environnement puis charger les mêmes splits :

```python
import numpy as np

data = np.load("data/processed/dataset_splits.npz", allow_pickle=False)
X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
print(X_train.shape, X_train.dtype, y_train.dtype)  # (7000, 8), float32, int64
```

Utiliser une dimension d'entrée **8** et le label positif **1**. Ne pas refaire les splits,
le scaling ou l'encodage. Ajouter TensorFlow/Keras seulement lors du développement du MLP.
Si des class weights sont employés, les calculer à partir de `y_train` uniquement :

```python
from sklearn.utils.class_weight import compute_class_weight

classes = np.array([0, 1])
weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weight = dict(zip(classes.tolist(), weights.tolist()))
```

Choisir architecture, hyperparamètres, early stopping et seuil uniquement sur validation.
Évaluer une fois le modèle final sur le même test ; produire un résultat `mlp` suivant le même
schema de métriques et sauvegarder le futur modèle séparément. Ne pas réentraîner RF/SVM.
Aucune conclusion « Deep Learning supérieur au ML » n'est possible à ce stade.

## Transmission à l'étudiant 3 — Streamlit

Cloner et charger les artefacts directement. Les six noms d'entrée et leurs unités sont
décrits ci-dessus ; `metadata["raw_schema"]` et `feature_names.json` sont les contrats machine.
Les chemins des modèles, métriques et figures sont dans `metadata["artifacts"]`.
Voici une **démonstration avec mesures inventées**, pas une observation industrielle réelle :

```python
import json
import joblib
import numpy as np
import pandas as pd

preprocessor = joblib.load("models/preprocessor.joblib")
model = joblib.load("models/random_forest.joblib")
with open("results/metadata.json", encoding="utf-8") as file:
    metadata = json.load(file)

raw = pd.DataFrame([{
    "Type": "M",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100,
}])
raw = raw.loc[:, metadata["feature_names"]["original_input_features"]]
transformed = preprocessor.transform(raw).astype(np.float32)
assert transformed.shape == (1, 8)
probability = float(model.predict_proba(transformed)[0, 1])
threshold = metadata["models"]["random_forest"]["threshold"]
prediction = int(probability >= threshold)
print({"failure_probability": probability, "threshold": threshold, "prediction": prediction})
```

**Appliquer le préprocesseur exactement une fois.** Ne jamais scaler de nouveau les arrays
transformés. Pour SVM, charger `models/svm.joblib` et son propre seuil `metadata["models"]["svm"]`.
Utiliser `predict_proba` et le seuil stocké, pas `predict` avec son seuil/règle par défaut.
Valider les catégories L/M/H, types, valeurs finies et unités dans le futur formulaire.
Ajouter Streamlit au moment de développer l'application, sans réentraîner les modèles.
La probabilité affichée doit rester présentée comme un score du modèle académique.

## Vérifications et reproductibilité

Les trois notebooks ont été exécutés dans un environnement virtuel neuf sous Python 3.12.
Les assertions vérifient les dimensions/labels, l'exclusion des colonnes interdites, la disjonction
des lignes, le fit du scaler sur 7 000 lignes, les dtypes, l'ordre des features et le reload joblib.
Un contrôle indépendant a reconstruit les splits, recalculé les seuils sur validation, recalculé
toutes les métriques depuis les modèles/arrays sauvegardés et testé l'inférence depuis une ligne brute.
Les PNG et liens d'images ont aussi été contrôlés. Le dataset et les modèles sont versionnés,
contrairement aux environnements, caches, secrets et outils temporaires.

## Dépannage

- `ModuleNotFoundError` : vérifier l'environnement actif et le kernel, réinstaller requirements.
- `sparse_output` inconnu ou avertissement de version joblib : utiliser les versions fixées.
- CSV introuvable : exécuter depuis la racine ou `notebooks/` et restaurer le fichier officiel.
- Modèle, metadata ou arrays absents/incohérents : exécuter 02 puis 03 dans l'ordre.
- Mauvais nombre de features : fournir six colonnes brutes au préprocesseur, huit transformées au modèle.
- PowerShell bloque `Activate.ps1` : utiliser directement `.venv\Scripts\python.exe -m pip install -r requirements.txt`
  puis `.venv\Scripts\jupyter.exe notebook`, sans modifier la politique de sécurité de la machine.
- Légères variations de temps ou d'arrondis : normales entre matériels ; conserver seed et versions.

## Limites et suite

La taille réduite des classes positives rend les métriques sensibles au split. Les résultats
décrivent un seul découpage, sans intervalle de confiance ni validation externe. Le seuil choisi
sur validation ne garantit pas le même recall en test ou en production. Les mécanismes du générateur
peuvent rendre le benchmark plus facile que des données terrain ; les incohérences de labels sont conservées.
Une future étude devra évaluer des données réelles, des splits temporels/groupés, la calibration,
les coûts des faux négatifs et faux positifs, et la stabilité des résultats.
Le MLP, la comparaison Deep Learning et Streamlit restent à réaliser par les étudiants 2 et 3.
