# Prédiction du prix des maisons (USA Real Estate)

Projet de Machine Learning supervisé (régression) suivant un pipeline complet :
Data Extraction → Data Validation → Data Preparation → Model Training → Model Evaluation → Model Validation → Trained Model → Model Serving.

## Objectif

Estimer le prix d'une maison américaine à partir de ses caractéristiques (chambres, salles de bain, surface, terrain, état, ville, code postal, statut de l'annonce).

## Données

- Source : *USA Real Estate Dataset* (Kaggle, `ahmedshahriarsakib/usa-real-estate-dataset`)
- Échantillon : 300 000 lignes tirées avec `random_state=42`
- Après nettoyage : 291 133 lignes (2,9 % supprimées)
- Découpage : 70 % train / 15 % validation / 15 % test

## Pipeline

| Étape | Actions |
|---|---|
| Extraction | Téléchargement via `kagglehub`, échantillon de 300 000 lignes |
| Validation | Valeurs manquantes (15 à 33 % sur certaines colonnes), doublons (0), outliers |
| Nettoyage | Prix entre 10 000 $ et le quantile 99 %, bed/bath ≤ 10, surface 300 à 10 000 sq ft, terrain ≤ 100 acres |
| Préparation | Split avant imputation, médiane calculée sur train, colonnes `*_missing`, `log1p(price)`, one-hot (status, state, top 50 villes), `StandardScaler` |
| Code postal | Target encoding out-of-fold avec smoothing (M = 20), 22 784 zips uniques |
| Modèles | Régression linéaire, MLP Keras (epochs, EarlyStopping, ReduceLROnPlateau), XGBoost |
| Sauvegarde | `xgb.json`, `mlp2.keras`, `preprocessing.pkl` |
| Serving | Application Gradio |

## Résultats

| Modèle | Données | R² validation | R² test |
|---|---|---|---|
| Régression linéaire | sans zip | 0,5706 | 0,5719 |
| MLP | sans zip | 0,6502 | 0,6524 |
| MLP2 | avec zip_te | 0,7482 | 0,7455 |
| **XGBoost** | avec zip_te | **0,7585** | **0,7560** |

Test final (XGBoost) : MAE ≈ 133 000 $, erreur médiane 23,3 %, 44,3 % des prédictions à ±20 % du prix réel.

L'écart entre validation et test est d'environ 0,003 en R², ce qui indique l'absence de surapprentissage notable.

## Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|---|---|---|
| Loss de 12,5 à l'epoch 1, val_loss qui explose | Cible log ≈ 12 alors que la sortie initiale du réseau est proche de 0 | `bias_initializer` à la moyenne de la cible, learning rate 0,0005, `ReduceLROnPlateau` |
| Modèle moyen (R² 0,65, erreur médiane 28 %) | `zip_code` supprimé, informations de localisation insuffisantes | Target encoding du code postal (R² +0,10) |
| Risque de fuite de données | Imputation et encodage avant le split | Split d'abord, ajustement de tous les transformeurs sur train uniquement, encodage out-of-fold |

## Limites

- Les prix sont ceux du marché américain. Les montants en dirhams sont une conversion d'affichage (taux fixe de 9,5), pas une estimation du marché marocain.
- Erreur médiane d'environ 23 % : l'outil donne un ordre de grandeur, pas une évaluation précise.
- Variables manquantes : état du bien, année de construction, quartier, écoles.
- Le jeu de test a été consulté une première fois avec une version antérieure du pipeline, puis une seconde fois pour le modèle final. Le choix du modèle s'est fait sur la validation.

## Utilisation

1. Ouvrir le notebook dans Google Colab.
2. Exécuter les cellules dans l'ordre (Exécution → Tout exécuter).
3. Pour réutiliser le modèle sauvegardé :

```python
import joblib, xgboost
xgb_model = xgboost.XGBRegressor()
xgb_model.load_model("xgb.json")
prep = joblib.load("preprocessing.pkl")
```

## Technologies

Python, pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras, Matplotlib, Gradio, Google Colab.
