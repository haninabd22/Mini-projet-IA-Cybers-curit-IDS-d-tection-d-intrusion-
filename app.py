"""Interface Streamlit - Mini-projet IDS (NSL-KDD).  Lancement : streamlit run app.py"""
import os
import json
import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
st.set_page_config(page_title="IDS - Comparaison de modèles", layout="wide")

if not os.path.exists(os.path.join(OUT, "resultats.csv")):
    st.error("Résultats introuvables. Lancez d'abord :  python ids_project.py")
    st.stop()

res = pd.read_csv(os.path.join(OUT, "resultats.csv"), index_col=0)
resume = json.load(open(os.path.join(OUT, "resume.json"), encoding="utf-8"))
img = lambda f: os.path.join(OUT, f)

st.title("🛡️ Détection d'intrusion (IDS) — comparaison de 4 modèles IA")
st.caption("Dataset NSL-KDD · KNN · SVM · Random Forest · Régression Logistique")

page = st.sidebar.radio("Étapes", ["0. Objectif", "1. Exploration", "2. Pré-traitement",
                                   "3. Modélisation & comparaison", "4. Tester le modèle"])

if page == "0. Objectif":
    st.header("Objectif mesurable")
    st.markdown("""
- **Tâche** : classer chaque connexion réseau en **Normale (0)** ou **Attaque (1)**.
- **Métrique principale** : **Recall ≥ 95 %** et **F1-score ≥ 95 %**.
- **Pourquoi ?** Dans un IDS, une attaque non détectée (faux négatif) coûte plus cher
  qu'une fausse alerte → le Recall est prioritaire, le F1 contrôle les fausses alertes.
""")

elif page == "1. Exploration":
    st.header("1. Analyse et exploration des données")
    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes", f"{resume['n_lignes']:,}")
    c2.metric("Colonnes", resume["n_colonnes"])
    c3.metric("Part d'attaques", f"{resume['taux_attaque']:.1%}")
    st.info("Aucune valeur manquante. Classes à peu près équilibrées (≈ 47 % d'attaques).")
    st.image(img("01_target.png"))
    st.image(img("02_categorielles_vs_target.png"))
    st.image(img("03_boxplots_features_target.png"))

elif page == "2. Pré-traitement":
    st.header("2. Pré-traitement")
    st.markdown(f"""
1. Suppression de `attack_type` / `difficulty` (fuite d'information) et des doublons
2. `dropna()` (aucune valeur manquante)
3. Variables à variance nulle supprimées : `{resume['variance_nulle']}`
4. Nouvelles variables : `log_src_bytes`, `log_dst_bytes`, `bytes_ratio`
5. Encodage `get_dummies` (protocol_type, service top 10, flag)
6. Variables redondantes (|corr| > 0.95) supprimées : `{resume['redondantes']}`
7. Split **train 80 % / test 20 %** stratifié, puis **StandardScaler**
8. Nombre final de features : **{resume['n_features_final']}**
""")
    st.image(img("04_correlation_target.png"))

elif page == "3. Modélisation & comparaison":
    st.header("3. Modélisation et comparaison")
    st.markdown("Évaluation : **validation croisée 5 folds (F1)** + **test set** jamais vu.")
    cols = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "CV F1 moyen",
            "Faux négatifs (attaques ratées)", "Faux positifs (fausses alertes)",
            "Temps entraînement (s)", "Temps prédiction (s)"]
    st.dataframe(res[cols].style.format(precision=4)
                 .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"], color="#c7e9c0"),
                 )
    st.image(img("07_comparaison_metriques.png"))
    st.image(img("05_matrices_confusion.png"))
    c1, c2 = st.columns(2)
    c1.image(img("06_roc.png"))
    if os.path.exists(img("08_importance_variables.png")):
        c2.image(img("08_importance_variables.png"))
    st.subheader("Analyse des erreurs")
    st.write(f"Meilleur modèle : **{resume['meilleur_modele']}** → "
             f"{resume['fn']} attaques ratées, {resume['fp']} fausses alertes.")
    st.dataframe(pd.read_csv(img("erreurs_fn_types.csv")))
    st.subheader("Décision")
    if resume["objectif_atteint"]:
        st.success(f"✅ Objectif atteint. Modèle retenu : **{resume['meilleur_modele']}**")
    else:
        st.warning("Objectif non atteint")

else:
    st.header("4. Tester le meilleur modèle")
    b = joblib.load(img("best_model.joblib"))
    st.write(f"Modèle : **{b['name']}** — échantillons tirés du test set.")
    i = st.slider("Choisir une connexion", 0, len(b["X_test"]) - 1, 0)
    row = b["X_test"].iloc[[i]]
    pred = int(b["model"].predict(b["scaler"].transform(row))[0])
    real = int(b["y_test"].iloc[i])
    c1, c2, c3 = st.columns(3)
    c1.metric("Prédiction", "🚨 ATTAQUE" if pred else "✅ Normal")
    c2.metric("Réalité", "Attaque" if real else "Normal")
    c3.metric("Type réel", b["attack_test"].iloc[i])
