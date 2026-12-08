"""
Mini-projet IA & Cybersécurité : Système de Détection d'Intrusion (IDS)
Dataset : NSL-KDD (KDDTrain+.txt)
Modèles comparés : KNN, SVM (linéaire), Random Forest, Régression Logistique

Démarche (Projet_Cyber) :
  0. Objectif mesurable
  1. Analyse et exploration des données (forme + fond)
  2. Pré-traitement
  3. Modélisation (évaluation, entraînement, optimisation, analyse des erreurs, décision)

Lancement :  python ids_project.py
Résultats  :  dossier outputs/  (figures, tableaux, modèles)  -> utilisés par app.py (Streamlit)
"""
import os
import time
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay)

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "KDDTrain+.txt")
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)
RANDOM_STATE = 42


def titre(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=110)
    plt.close(fig)


# =====================================================================
# 0. OBJECTIF MESURABLE
# =====================================================================
titre("0. OBJECTIF")
print("""Objectif : prédire si une connexion réseau est NORMALE (0) ou une ATTAQUE (1).
Métrique principale : RECALL (classe attaque) >= 95 %  et  F1-score >= 95 %.
Pourquoi pas l'accuracy seule ? Dans un IDS, laisser passer une attaque (faux négatif)
coûte beaucoup plus cher qu'une fausse alerte. Le Recall mesure la part des attaques
réellement détectées ; le F1 garde un équilibre avec la Precision (fausses alertes).""")

# =====================================================================
# 1. ANALYSE ET EXPLORATION DES DONNÉES
# =====================================================================
titre("1. ANALYSE ET EXPLORATION")
cols = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "attack_type", "difficulty"]

# 1.1 Chargement
df = pd.read_csv(DATA, names=cols)
print("Chargement OK")

# --- Analyse de la forme ---
print("\n--- Analyse de la forme ---")
print("5 premières lignes :\n", df.head())
print("\n5 dernières lignes :\n", df.tail())
print(f"\nNombre de lignes : {df.shape[0]}  |  Nombre de colonnes : {df.shape[1]}")
print("\nTypes de variables :\n", df.dtypes.value_counts())
print("Variables catégorielles :", list(df.select_dtypes("object").columns))
print("Valeurs manquantes totales :", int(df.isna().sum().sum()))
print("Lignes dupliquées :", int(df.duplicated().sum()))

# Target binaire : normal = 0, toute attaque = 1
df["label"] = (df["attack_type"] != "normal").astype(int)
print("\nTarget = 'label' (0 = normal, 1 = attaque)")
print(df["label"].value_counts(normalize=True).rename({0: "normal", 1: "attaque"}).round(3))

# --- Analyse du fond ---
print("\n--- Analyse du fond ---")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
df["label"].map({0: "Normal", 1: "Attaque"}).value_counts().plot.bar(ax=ax[0], color=["#2b8cbe", "#e34a33"])
ax[0].set_title("Distribution de la target")
df[df.label == 1]["attack_type"].value_counts().head(10).plot.barh(ax=ax[1], color="#e34a33")
ax[1].set_title("Top 10 types d'attaques")
save(fig, "01_target.png")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, ["protocol_type", "flag", "service"]):
    top = df[c].value_counts().head(8).index
    sns.countplot(data=df[df[c].isin(top)], x=c, hue="label", ax=a, order=top)
    a.set_title(f"{c} vs target"); a.tick_params(axis="x", rotation=45)
save(fig, "02_categorielles_vs_target.png")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, ["count", "same_srv_rate", "dst_host_serror_rate"]):
    sns.boxplot(data=df, x="label", y=c, ax=a)
    a.set_title(f"{c} selon la target"); a.set_xticklabels(["Normal", "Attaque"])
save(fig, "03_boxplots_features_target.png")

# Outliers (méthode IQR) sur les variables d'octets
for c in ["src_bytes", "dst_bytes", "duration"]:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    n = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    print(f"Outliers IQR dans {c} : {n}  (max = {df[c].max()})")
print("-> Les valeurs extrêmes d'octets correspondent souvent à de vraies attaques :")
print("   on ne les supprime pas, on applique log(1+x) pour réduire leur effet.")

# =====================================================================
# 2. PRÉ-TRAITEMENT
# =====================================================================
titre("2. PRÉ-TRAITEMENT")
data = df.drop(columns=["attack_type", "difficulty"]).drop_duplicates()
print("Suppression de attack_type et difficulty (fuite d'information) + doublons ->", data.shape)

# Valeurs manquantes
data = data.dropna()
print("dropna() -> aucune valeur manquante, forme :", data.shape)

# Sélection de variables : variance nulle
nunique = data.nunique()
const = list(nunique[nunique <= 1].index)
data = data.drop(columns=const)
print("Variables à variance nulle supprimées :", const)

# Création de nouvelles variables
data["log_src_bytes"] = np.log1p(data["src_bytes"])
data["log_dst_bytes"] = np.log1p(data["dst_bytes"])
data["bytes_ratio"] = data["src_bytes"] / (data["dst_bytes"] + 1)
data = data.drop(columns=["src_bytes", "dst_bytes"])
print("Nouvelles variables : log_src_bytes, log_dst_bytes, bytes_ratio")

# Encodage : one-hot (protocol, flag) ; service a 70 valeurs -> on garde les 10 plus fréquentes
top_srv = data["service"].value_counts().head(10).index
data["service"] = np.where(data["service"].isin(top_srv), data["service"], "other_srv")
data = pd.get_dummies(data, columns=["protocol_type", "service", "flag"], dtype=int)
print("Encodage get_dummies -> forme :", data.shape)

# Sélection : variables redondantes (corrélation > 0.95)
X = data.drop(columns="label"); y = data["label"]
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
redond = [c for c in upper.columns if (upper[c] > 0.95).any()]
X = X.drop(columns=redond)
print(f"Variables redondantes (|corr|>0.95) supprimées ({len(redond)}) :", redond)

fig, ax = plt.subplots(figsize=(8, 7))
top_corr = X.corrwith(y).abs().sort_values(ascending=False).head(15)
top_corr.plot.barh(ax=ax, color="#2b8cbe"); ax.invert_yaxis()
ax.set_title("Top 15 variables corrélées avec la target")
save(fig, "04_correlation_target.png")
print("Nombre final de features :", X.shape[1])

# Train / Test (80/20 stratifié)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train : {X_train.shape}  |  Test : {X_test.shape}")

# Normalisation (fit sur le train uniquement)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print("StandardScaler appliqué (fit sur train, transform sur test)")

# =====================================================================
# 3. MODÉLISATION
# =====================================================================
titre("3. MODÉLISATION")
print("Système d'évaluation : validation croisée stratifiée 5 folds (F1) sur le train,")
print("puis évaluation finale sur le test set (jamais vu). random_state fixé = reproductible.")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM (linéaire)": LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
    "Régression Logistique": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
}


def evaluer(name, model):
    t0 = time.time(); model.fit(X_train_s, y_train); t_train = time.time() - t0
    t0 = time.time(); y_pred = model.predict(X_test_s); t_pred = time.time() - t0
    score = model.predict_proba(X_test_s)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test_s)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "Modèle": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, score),
        "Faux négatifs (attaques ratées)": int(fn),
        "Faux positifs (fausses alertes)": int(fp),
        "Temps entraînement (s)": t_train,
        "Temps prédiction (s)": t_pred,
    }, cm, y_pred


results, cms, preds = [], {}, {}
for name, model in models.items():
    print(f"\n>>> {name}")
    cv_f1 = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="f1", n_jobs=-1)
    print(f"   CV F1 (5 folds) : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    res, cm, y_pred = evaluer(name, model)
    res["CV F1 moyen"] = cv_f1.mean(); res["CV F1 std"] = cv_f1.std()
    results.append(res); cms[name] = cm; preds[name] = y_pred
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attaque"], digits=4))

res_df = pd.DataFrame(results).set_index("Modèle")
print("\nTableau comparatif (test set) :\n", res_df.round(4).to_string())

# Matrices de confusion
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for a, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["Normal", "Attaque"], yticklabels=["Normal", "Attaque"])
    a.set_title(name); a.set_xlabel("Prédit"); a.set_ylabel("Réel")
save(fig, "05_matrices_confusion.png")

# Courbes ROC
fig, ax = plt.subplots(figsize=(7, 6))
for name, model in models.items():
    RocCurveDisplay.from_estimator(model, X_test_s, y_test, ax=ax, name=name)
ax.plot([0, 1], [0, 1], "k--"); ax.set_title("Courbes ROC")
save(fig, "06_roc.png")

# Comparaison des métriques
fig, ax = plt.subplots(figsize=(11, 5))
res_df[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]].plot.bar(ax=ax)
ax.set_ylim(0.85, 1.0); ax.set_title("Comparaison des 4 modèles"); ax.tick_params(axis="x", rotation=0)
ax.axhline(0.95, color="red", ls="--", lw=1, label="Objectif 95 %"); ax.legend(loc="lower right")
save(fig, "07_comparaison_metriques.png")

# --- Optimisation des hyperparamètres (2 meilleurs modèles selon le F1 en CV) ---
titre("3.b OPTIMISATION DES HYPERPARAMÈTRES (GridSearchCV)")
grids = {
    "KNN": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
    "SVM (linéaire)": {"C": [0.1, 1, 10]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [None, 20]},
    "Régression Logistique": {"C": [0.1, 1, 10]},
}
best2 = res_df["CV F1 moyen"].sort_values(ascending=False).head(2).index.tolist()
print("Modèles retenus pour l'optimisation :", best2)
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
tuned = {}
for name in best2:
    gs = GridSearchCV(models[name], grids[name], scoring="f1", cv=cv3, n_jobs=-1)
    gs.fit(X_train_s, y_train)
    print(f"{name} -> meilleurs paramètres : {gs.best_params_}  (CV F1 = {gs.best_score_:.4f})")
    res, cm, y_pred = evaluer(name + " (optimisé)", gs.best_estimator_)
    res["CV F1 moyen"] = gs.best_score_; res["CV F1 std"] = np.nan
    res["Meilleurs paramètres"] = json.dumps(gs.best_params_)
    tuned[name] = (gs.best_estimator_, res, cm, y_pred)

tuned_df = pd.DataFrame([v[1] for v in tuned.values()]).set_index("Modèle")
print("\nRésultats après optimisation :\n", tuned_df.drop(columns="Meilleurs paramètres").round(4).to_string())

# --- Analyse des erreurs du meilleur modèle ---
titre("3.c ANALYSE DES ERREURS")
all_df = pd.concat([res_df, tuned_df])
best_name = all_df.sort_values(["F1-score", "Recall"], ascending=False).index[0]
base = best_name.replace(" (optimisé)", "")
best_model = tuned[base][0] if "(optimisé)" in best_name else models[base]
y_best = best_model.predict(X_test_s)

test_info = df.loc[X_test.index, ["attack_type", "protocol_type", "service"]].copy()
test_info["réel"] = y_test.values; test_info["prédit"] = y_best
fn_df = test_info[(test_info["réel"] == 1) & (test_info["prédit"] == 0)]
fp_df = test_info[(test_info["réel"] == 0) & (test_info["prédit"] == 1)]
print(f"Meilleur modèle : {best_name}")
print(f"Attaques ratées (FN) : {len(fn_df)} -> types :\n{fn_df['attack_type'].value_counts().head(8)}")
print(f"Fausses alertes (FP) : {len(fp_df)} -> services :\n{fp_df['service'].value_counts().head(5)}")
print("-> Les erreurs restantes concernent surtout des types d'attaques peu représentés")
print("   (quelques exemples seulement) : piste d'amélioration = rééquilibrage (class_weight, SMOTE).")
fn_df["attack_type"].value_counts().to_csv(os.path.join(OUT, "erreurs_fn_types.csv"))

if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8, 6)); imp.plot.barh(ax=ax, color="#31a354"); ax.invert_yaxis()
    ax.set_title(f"Importance des variables - {best_name}")
    save(fig, "08_importance_variables.png")

# --- Prise de décision ---
titre("3.d PRISE DE DÉCISION")
r = all_df.loc[best_name]
ok = r["Recall"] >= 0.95 and r["F1-score"] >= 0.95
print(f"Modèle retenu : {best_name}")
print(f"Recall = {r['Recall']:.4f} | F1 = {r['F1-score']:.4f} | Accuracy = {r['Accuracy']:.4f}")
print("Objectif atteint ✅" if ok else "Objectif NON atteint ❌")

# --- Sauvegardes pour l'interface Streamlit ---
all_df.to_csv(os.path.join(OUT, "resultats.csv"))
joblib.dump({"model": best_model, "scaler": scaler, "features": list(X.columns),
             "name": best_name, "X_test": X_test.head(300), "y_test": y_test.head(300),
             "attack_test": df.loc[X_test.index[:300], "attack_type"]},
            os.path.join(OUT, "best_model.joblib"))
with open(os.path.join(OUT, "resume.json"), "w", encoding="utf-8") as f:
    json.dump({"n_lignes": int(df.shape[0]), "n_colonnes": int(df.shape[1]),
               "n_features_final": int(X.shape[1]), "taux_attaque": float(df["label"].mean()),
               "variance_nulle": const, "redondantes": redond, "meilleur_modele": best_name,
               "objectif_atteint": bool(ok), "fn": int(len(fn_df)), "fp": int(len(fp_df))},
              f, ensure_ascii=False, indent=2)
print(f"\nTous les résultats sont dans : {OUT}")
print("Pour l'interface : streamlit run app.py")
