import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Définition des chemins
PROCESSED_DIR = "data/processed"
TRAIN_DATA_PATH = os.path.join(PROCESSED_DIR, "train.csv")
TEST_DATA_PATH = os.path.join(PROCESSED_DIR, "test.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.pkl")

def train():
    print("⏳ Chargement des données d'entraînement et de test...")
    try:
        train_df = pd.read_csv(TRAIN_DATA_PATH)
        test_df = pd.read_csv(TEST_DATA_PATH)
    except FileNotFoundError as e:
        print(f"❌ Erreur : {e}. Avez-vous exécuté src/data_prep.py ?")
        return

    # Séparation des features (X) et de la target (y)
    X_train, y_train = train_df['phrase'], train_df['label']
    X_test, y_test = test_df['phrase'], test_df['label']

    print("🧠 Création du pipeline NLP (TF-IDF + Régression Logistique)...")
    # Le Pipeline scikit-learn permet d'encapsuler la transformation et l'entraînement
    # C'est une excellente pratique MLOps car cela évite les fuites de données (data leakage)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(random_state=42, max_iter=1000))
    ])

    print("🚀 Entraînement du modèle en cours...")
    pipeline.fit(X_train, y_train)

    print("📊 Évaluation du modèle sur le jeu de test...")
    y_pred = pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n✅ Accuracy globale : {accuracy:.4f}")
    print("\nRapport de classification détaillé :")
    # Rappel : 0 = Négatif, 1 = Neutre, 2 = Positif
    print(classification_report(y_test, y_pred, target_names=["Négatif", "Neutre", "Positif"]))

    print("💾 Sauvegarde du modèle...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"✅ Modèle exporté avec succès vers : {MODEL_PATH}")

if __name__ == "__main__":
    train()
