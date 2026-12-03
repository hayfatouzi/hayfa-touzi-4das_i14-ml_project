import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ==========================================
# 1. PREPARATION DES DONNEES
# ==========================================


def prepare_data(data_path="Churn_Modelling.csv", fit_scaler=True):
    """Charge et prépare les données pour le modèle."""

    encoder = LabelEncoder()

    # Chargement des données
    data = pd.read_csv(data_path)

    # Suppression des colonnes inutiles
    data = data.drop(["Surname", "Geography"], axis=1)

    # Suppression des valeurs manquantes
    data = data.dropna()

    # Encodage de Gender
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Séparation des caractéristiques et de la cible
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # Séparation des données : 80% train et 20% test
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    # Création ou chargement du scaler
    if fit_scaler:
        scaler = StandardScaler()

        # Ajustement sur les données d'entraînement
        x_train_scaled = scaler.fit_transform(x_train)

        # Sauvegarde du scaler
        joblib.dump(scaler, "scaler.joblib")

    else:
        # Chargement du scaler existant
        scaler = joblib.load("scaler.joblib")

        # Transformation sans nouvel ajustement
        x_train_scaled = scaler.transform(x_train)

    # Transformation des données de test
    x_test_scaled = scaler.transform(x_test)

    return x_train_scaled, x_test_scaled, y_train, y_test


# ==========================================
# 2. ENTRAINEMENT DU MODELE
# ==========================================


def train_model(x_train, y_train):
    """Entraîne un modèle Random Forest."""

    # Création du modèle
    model = RandomForestClassifier(n_estimators=100, random_state=1)

    # Entraînement du modèle
    model.fit(x_train, y_train)

    return model


# ==========================================
# 3. EVALUATION DU MODELE
# ==========================================


def evaluate_model(model, x_test, y_test):
    """Évalue les performances du modèle."""

    # Prédiction sur les données de test
    y_pred = model.predict(x_test)

    # Calcul de l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Affichage du résultat
    print(f"Accuracy: {accuracy}")

    return accuracy


# ==========================================
# 4. PREDICTION
# ==========================================


def predict(features):
    """Effectue des prédictions avec le modèle sauvegardé."""

    # Chargement du modèle
    model = load_model()

    # Prédiction
    prediction = model.predict(features)

    return prediction


# ==========================================
# 5. SAUVEGARDE DU MODELE
# ==========================================


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné."""

    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


# ==========================================
# 6. CHARGEMENT DU MODELE
# ==========================================


def load_model(model_path="model.joblib"):
    """Charge un modèle précédemment sauvegardé."""

    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model
