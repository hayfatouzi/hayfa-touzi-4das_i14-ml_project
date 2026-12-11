import subprocess  # nosec B404
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ==========================================
# CONFIGURATION MLFLOW
# ==========================================

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "customer-churn"
PROJECT_DIR = Path(__file__).resolve().parent


def configure_mlflow():
    """Configure le serveur et l'experience MLflow."""

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def get_git_commit():
    """Recupere le commit Git courant."""

    try:
        return subprocess.check_output(  # nosec B603, B607
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_DIR,
            text=True,
        ).strip()

    except (subprocess.SubprocessError, OSError):
        return "unknown"


# ==========================================
# 1. PREPARATION DES DONNEES
# ==========================================


def prepare_data(data_path="Churn_Modelling.csv", fit_scaler=True):
    """Charge et prepare les donnees pour le modele."""

    encoder = LabelEncoder()

    data = pd.read_csv(data_path)

    data = data.drop(["Surname", "Geography"], axis=1)

    data = data.dropna()

    data["Gender"] = encoder.fit_transform(data["Gender"])

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1,
    )

    if fit_scaler:
        scaler = StandardScaler()

        x_train_scaled = scaler.fit_transform(x_train)

        joblib.dump(scaler, "scaler.joblib")

    else:
        scaler = joblib.load("scaler.joblib")

        x_train_scaled = scaler.transform(x_train)

    x_test_scaled = scaler.transform(x_test)

    return x_train_scaled, x_test_scaled, y_train, y_test


# ==========================================
# 2. ENTRAINEMENT DU MODELE + MLFLOW
# ==========================================


def train_model(
    x_train,
    y_train,
    n_estimators=100,
    tracking=False,
):
    """Entraine un Random Forest avec suivi MLflow optionnel."""

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=1,
    )

    # Compatibilite avec les anciens tests
    if not tracking:
        model.fit(x_train, y_train)
        return model

    configure_mlflow()

    with mlflow.start_run(run_name=f"rf-{n_estimators}-arbres") as run:

        # Enregistrement des parametres
        mlflow.log_params(model.get_params())

        mlflow.log_params(
            {
                "test_size": 0.2,
                "train_size": len(x_train),
                "n_features": x_train.shape[1],
                "dataset": "Churn_Modelling.csv",
            }
        )

        # Enregistrement des tags
        mlflow.set_tags(
            {
                "author": "Hayfa Touzi",
                "model_name": "RandomForestClassifier",
                "git_commit": get_git_commit(),
                "project": "Customer Churn",
                "preprocessing": "StandardScaler",
            }
        )

        # Entrainement du modele
        model.fit(x_train, y_train)

        # Sauvegarde du modele avec MLflow 3

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Enregistrement du scaler
        mlflow.log_artifact(
            "scaler.joblib",
            artifact_path="preprocessing",
        )

        run_id = run.info.run_id

        print(f"MLflow run ID: {run_id}")

    return model, run_id


# ==========================================
# 3. EVALUATION DU MODELE + MLFLOW
# ==========================================


def evaluate_model(model, x_test, y_test, run_id=None):
    """Evalue le modele et enregistre les metriques."""

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy}")

    if run_id is not None:

        configure_mlflow()

        # Reouverture du meme run MLflow
        with mlflow.start_run(run_id=run_id):

            metrics = {
                "accuracy": accuracy,
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1_score": f1_score(y_test, y_pred, zero_division=0),
            }

            mlflow.log_metrics(metrics)

            mlflow.log_param("evaluation_size", len(x_test))

            # Creation de la matrice de confusion
            with TemporaryDirectory() as directory:

                image_path = Path(directory) / "confusion_matrix.png"

                display = ConfusionMatrixDisplay.from_predictions(
                    y_test,
                    y_pred,
                    cmap="Blues",
                )

                display.ax_.set_title("Confusion Matrix")
                display.figure_.tight_layout()
                display.figure_.savefig(image_path)

                plt.close(display.figure_)

                mlflow.log_artifact(str(image_path))

            print("MLflow metrics:", metrics)

    return accuracy


# ==========================================
# 4. PREDICTION
# ==========================================


def predict(features, model=None):
    """Effectue des predictions avec le modele entraine."""

    if model is None:
        model = load_model()

    prediction = model.predict(features)

    return prediction


# ==========================================
# 5. SAUVEGARDE DU MODELE
# ==========================================


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modele entraine."""

    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


# ==========================================
# 6. CHARGEMENT DU MODELE
# ==========================================


def load_model(model_path="model.joblib"):
    """Charge un modele precedemment sauvegarde."""

    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model
