import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Chemins des fichiers
RAW_DATA_PATH = "data/raw/dataset_etudiants_cameroon.csv"
PROCESSED_DIR = "data/processed"
TRAIN_DATA_PATH = os.path.join(PROCESSED_DIR, "train.csv")
TEST_DATA_PATH = os.path.join(PROCESSED_DIR, "test.csv")

def prepare_data():
    print(f"⏳ Chargement des données brutes depuis {RAW_DATA_PATH}...")
    
    try:
        df = pd.read_csv(RAW_DATA_PATH)
    except FileNotFoundError:
        print(f"❌ Erreur : Le fichier {RAW_DATA_PATH} est introuvable.")
        return

    # 1. Sélection des colonnes pertinentes
    # Pour l'analyse de sentiments, le texte et le label sont les plus importants.
    # On garde aussi quelques métadonnées pour d'éventuelles analyses ultérieures.
    columns_to_keep = ['phrase', 'sentiment', 'theme', 'ville']
    df = df[columns_to_keep]

    print(f"✅ Données chargées : {df.shape[0]} lignes et {df.shape[1]} colonnes.")

    # 2. Nettoyage et vérification des valeurs manquantes
    df = df.dropna(subset=['phrase', 'sentiment'])
    
    # 3. Encodage de la variable cible (sentiment)
    # Les modèles ML préfèrent les nombres aux chaînes de caractères
    sentiment_mapping = {
        "négatif": 0,
        "neutre": 1,
        "positif": 2
    }
    df['label'] = df['sentiment'].map(sentiment_mapping)
    
    # On supprime l'ancienne colonne textuelle pour ne garder que le label numérique
    df = df.drop(columns=['sentiment'])

    # 4. Séparation Train / Test (80% / 20%)
    # On utilise 'stratify' pour s'assurer d'avoir la même proportion de sentiments dans les deux jeux
    print("🔀 Séparation des données en Train / Test (80/20)...")
    train_df, test_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=df['label']
    )

    # 5. Sauvegarde des données traitées
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)
    
    print(f"💾 Données sauvegardées dans {PROCESSED_DIR}/ :")
    print(f"   - Train set : {train_df.shape[0]} lignes")
    print(f"   - Test set  : {test_df.shape[0]} lignes")

if __name__ == "__main__":
    prepare_data()
