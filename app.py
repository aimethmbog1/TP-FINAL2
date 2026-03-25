import streamlit as st
import joblib
import os

# Configuration de la page
st.set_page_config(page_title="Analyse de Sentiments", page_icon="🎓", layout="centered")

st.title("🎓 Analyse de Sentiments - Avis Étudiants")
st.write("Cette application utilise un modèle de Machine Learning pour analyser le sentiment (Positif, Neutre, Négatif) d'un avis étudiant sur son université.")

# Chargement du modèle
@st.cache_resource
def load_model():
    model_path = "models/sentiment_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.error("❌ Modèle introuvable. Veuillez exécuter src/train.py pour générer le modèle.")
else:
    # Zone de saisie
    user_input = st.text_area("Entrez un avis étudiant ici :", placeholder="Ex: Les infrastructures sont excellentes et les profs compétents.")

    if st.button("Analyser le sentiment"):
        if user_input.strip() == "":
            st.warning("Veuillez entrer un texte.")
        else:
            # Prédiction
            prediction = model.predict([user_input])[0]
            
            # Affichage du résultat
            if prediction == 2:
                st.success("🟢 Sentiment Positif")
            elif prediction == 1:
                st.info("🟡 Sentiment Neutre")
            else:
                st.error("🔴 Sentiment Négatif")
