# Prédiction de la réadmission de patients diabétiques

Projet de Machine Learning (ESI, filière ICSD) sur le dataset **Diabetes 130-US Hospitals (1999-2008)** :
101 766 hospitalisations, 50 variables. L'objectif est de prédire si un patient diabétique sera réadmis
(`<30` jours, `>30` jours ou `NO`), en combinant apprentissage non supervisé et supervisé.

## Démarche

1. **EDA** : valeurs manquantes, distribution de la cible, relations avec la réadmission
2. **Cleaning** : remplacement des `?`, suppression des identifiants et des colonnes à plus de 40 % de valeurs manquantes
3. **Feature selection** raisonnée
4. **Feature engineering** : âge en valeur numérique, regroupement des diagnostics par grandes familles, PCA (90 % de variance)
5. **Clustering** : MiniBatchKMeans, choix de k par score de silhouette
6. **Enrichissement** : ajout du cluster comme nouvelle variable explicative
7. **Classification** : pipeline scikit-learn (imputation, one-hot encoding, régression logistique) sur un échantillon stratifié de 30 000 lignes

## Résultats

| Métrique | Valeur |
|---|---|
| Accuracy | 0,56 |
| F1 pondéré | 0,49 |
| Score de silhouette (k = 2) | 0,20 |

La classe `<30` (réadmission rapide) reste très difficile à prédire avec un modèle linéaire, à cause du
déséquilibre des classes. Pistes d'amélioration : rééquilibrage (class weights, SMOTE), modèles à base
d'arbres (Random Forest, XGBoost), formulation binaire `<30` contre le reste.

## Lancer le notebook

1. Télécharger le dataset sur l'[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
2. Placer `diabetic_data.csv` dans le dossier `data/`
3. Installer les dépendances puis ouvrir le notebook :

```bash
python -m pip install -r requirements.txt
jupyter notebook diabetes_readmission.ipynb
```

## Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn.

## Auteur

**Taha Nadi** · [GitHub](https://github.com/REVEX04)
