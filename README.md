# Mini-projet IA & Cybersécurité — IDS (détection d'intrusion)

Dataset : **NSL-KDD** (`data/KDDTrain+.txt`, déjà inclus dans le zip)
Modèles comparés : **KNN, SVM linéaire, Random Forest, Régression Logistique**

## Démarche (Projet_Cyber)
0. **Objectif** : classer chaque connexion en Normale ou Attaque, avec un Recall ≥ 95 % et un F1 ≥ 95 %
1. **Exploration** : forme (target, lignes/colonnes, types, NaN) et fond (graphiques, outliers)
2. **Pré-traitement** : doublons, dropna, variance nulle, nouvelles variables, get_dummies, redondance, split 80/20, StandardScaler
3. **Modélisation** : validation croisée sur 5 folds, 4 modèles, toutes les métriques, GridSearchCV, analyse des erreurs, décision
4. **Interface** : Streamlit (`app.py`)

## Lancer le projet
```bash
# 1) Se placer dans le dossier
cd ids_projet

# 2) (Optionnel) Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / Mac

# 3) Installer les bibliothèques
pip install -r requirements.txt

# 4) Lancer l'entraînement et la comparaison (~3-5 min)
python ids_project.py

# 5) Lancer l'interface
streamlit run app.py
```
Le navigateur s'ouvre sur http://localhost:8501.
Le dossier `outputs/` contient déjà des résultats : l'étape 4 n'est donc obligatoire que si vous voulez les régénérer.
