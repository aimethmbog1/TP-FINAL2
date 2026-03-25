import os
import joblib

MODEL_PATH = "models/sentiment_model.pkl"

def test_model_exists():
    """Vérifie que le modèle a bien été généré et sauvegardé."""
    assert os.path.exists(MODEL_PATH), "Le fichier du modèle n'existe pas."

def test_model_prediction():
    """Vérifie que le modèle est capable de faire une prédiction basique."""
    model = joblib.load(MODEL_PATH)
    
    # On utilise des phrases issues de la même distribution que l'entraînement
    textes = [
        "Jean Onana à Yaoundé dit : Les infrastructures sont excellentes sur la vie universitaire.",
        "Fatou Issa à Douala dit : Les enseignants manquent d'expérience sur la qualité des enseignants."
    ]
    
    predictions = model.predict(textes)
    
    # On s'attend à ce que le premier soit positif (2) et le second négatif (0)
    assert len(predictions) == 2, "Le modèle n'a pas renvoyé le bon nombre de prédictions."
    assert predictions[0] == 2, f"Erreur: attente Positif (2), obtenu {predictions[0]}"
    assert predictions[1] == 0, f"Erreur: attente Négatif (0), obtenu {predictions[1]}"
