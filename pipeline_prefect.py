import argparse
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

import pandas as pd

from prefect import flow, task, get_run_logger
from prefect.cache_policies import NO_CACHE

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

# ==========================================
# CONFIGURATION DU PROJET
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "git_sync.py",
    "orchestration_prefect.py",
    "deploiement_prefect.py",
    "app.py",
    "streamlit_app.py",
    "webhook_receiver.py",
]


# ==========================================
# FONCTION D'EXECUTION DES COMMANDES
# ==========================================


def run_command(module, *args):
    """Execute une commande avec le Python du projet."""

    allowed_modules = {
        "pip",
        "black",
        "flake8",
        "bandit",
        "pytest",
    }

    if module not in allowed_modules:
        raise ValueError(f"Module non autorise : {module}")

    command = [sys.executable, "-m", module, *args]

    subprocess.run(  # nosec B603
        command,
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 1 : INSTALLATION DES DEPENDANCES
# ==========================================


@task(name="Install dependencies", cache_policy=NO_CACHE)
def task_install():
    run_command("pip", "install", "-r", "requirements.txt")

    get_run_logger().info("Dependencies installed")


# ==========================================
# TASK 2 : FORMATAGE DU CODE
# ==========================================


@task(name="Format code", cache_policy=NO_CACHE)
def task_format():
    run_command("black", *CODE_FILES)

    get_run_logger().info("Code formatted successfully")


# ==========================================
# TASK 3 : QUALITE DU CODE
# ==========================================


@task(name="Check code quality", cache_policy=NO_CACHE)
def task_quality():
    run_command(
        "flake8",
        "--max-line-length=88",
        "--extend-ignore=E203",
        *CODE_FILES,
    )

    get_run_logger().info("Code quality check passed")


# ==========================================
# TASK 4 : SECURITE DU CODE
# ==========================================


@task(name="Check code security", cache_policy=NO_CACHE)
def task_security():
    run_command("bandit", *CODE_FILES)

    get_run_logger().info("Security check passed")


# ==========================================
# TASK 5 : TESTS UNITAIRES
# ==========================================


@task(name="Run unit tests", cache_policy=NO_CACHE)
def task_tests():
    run_command(
        "pytest",
        "test_model_pipeline.py",
        "tests/test_api.py",
        "-v",
        "--cov=model_pipeline",
        "--cov-report=term-missing",
    )

    get_run_logger().info("All unit tests passed")


# ==========================================
# TASK 6 : PREPARATION DES DONNEES
# ==========================================


@task(name="Prepare data", cache_policy=NO_CACHE)
def task_prepare_data(fit_scaler=True):
    data = prepare_data(
        data_path=PROJECT_DIR / "Churn_Modelling.csv",
        fit_scaler=fit_scaler,
    )

    get_run_logger().info("Data prepared successfully")

    return data


# ==========================================
# TASK 7 : ENTRAINEMENT DU MODELE
# ==========================================


@task(name="Train model", cache_policy=NO_CACHE)
def task_train_model(x_train, y_train, n_estimators=100):

    model, run_id = train_model(
        x_train,
        y_train,
        n_estimators=n_estimators,
        tracking=True,
    )

    get_run_logger().info("Model trained successfully")
    get_run_logger().info(f"MLflow run ID: {run_id}")

    return model, run_id


# ==========================================
# TASK 8 : SAUVEGARDE DU MODELE
# ==========================================


@task(name="Save model", cache_policy=NO_CACHE)
def task_save_model(model):
    save_model(
        model,
        model_path=PROJECT_DIR / "model.joblib",
    )

    get_run_logger().info("Model saved successfully")


# ==========================================
# TASK 9 : CHARGEMENT DU MODELE
# ==========================================


@task(name="Load model", cache_policy=NO_CACHE)
def task_load_model():
    model = load_model(model_path=PROJECT_DIR / "model.joblib")

    get_run_logger().info("Model loaded successfully")

    return model


# ==========================================
# TASK 10 : EVALUATION DU MODELE
# ==========================================


@task(name="Evaluate model", cache_policy=NO_CACHE)
def task_evaluate_model(model, x_test, y_test, run_id=None):

    accuracy = evaluate_model(
        model,
        x_test,
        y_test,
        run_id=run_id,
    )

    get_run_logger().info(f"Model accuracy: {accuracy:.4f}")

    return accuracy


# ==========================================
# TASK 11 : PREDICTION
# ==========================================


@task(name="Start FastAPI", cache_policy=NO_CACHE)
def task_start_api():
    get_run_logger().info("Starting FastAPI server")

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "0.0.0.0",  # nosec B104
            "--port",
            "8000",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="Predict", cache_policy=NO_CACHE)
def task_predict(features):
    predictions = predict(features)

    get_run_logger().info(f"Number of predictions: {len(predictions)}")

    return predictions


# ==========================================
# TASK 12 : SAUVEGARDE DES PREDICTIONS
# ==========================================


@task(name="Save predictions", cache_policy=NO_CACHE)
def task_save_predictions(predictions):
    output_path = PROJECT_DIR / "predictions.csv"

    results = pd.DataFrame(
        {
            "Prediction": predictions,
        }
    )

    results.to_csv(output_path, index=False)

    get_run_logger().info(f"Predictions saved to {output_path}")

    return str(output_path)


# ==========================================
# TASK 13 : NETTOYAGE
# ==========================================


@task(name="Clean temporary files", cache_policy=NO_CACHE)
def task_clean():
    logger = get_run_logger()

    folders = [
        "__pycache__",
        ".pytest_cache",
        "htmlcov",
    ]

    for folder in folders:
        path = PROJECT_DIR / folder

        if path.exists():
            shutil.rmtree(path)
            logger.info(f"Deleted folder: {folder}")

    coverage_file = PROJECT_DIR / ".coverage"

    if coverage_file.exists():
        coverage_file.unlink()
        logger.info("Coverage file deleted")

    logger.info("Temporary files cleaned successfully")


@task(name="Start Streamlit", cache_policy=NO_CACHE)
def task_start_ui():
    get_run_logger().info("Starting Streamlit")

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


# ==========================================
# FLOW 1 : PIPELINE COMPLET
# ==========================================


@flow(name="all", log_prints=True)
def flow_all(n_estimators=100):

    logger = get_run_logger()

    logger.info("Starting complete MLOps pipeline")

    # Installation
    task_install()

    # Controle du code
    task_format()
    task_quality()
    task_security()
    task_tests()

    # Preparation des donnees
    x_train, x_test, y_train, y_test = task_prepare_data(fit_scaler=True)

    # Entrainement avec MLflow
    model, run_id = task_train_model(
        x_train,
        y_train,
        n_estimators,
    )

    # Sauvegarde du modele
    task_save_model(model)

    # Evaluation dans le meme run MLflow
    accuracy = task_evaluate_model(
        model,
        x_test,
        y_test,
        run_id,
    )

    logger.info("Complete pipeline finished successfully")

    return accuracy


# ==========================================
# FLOW 2 : ENTRAINEMENT
# ==========================================


@flow(name="train", log_prints=True)
def flow_train(n_estimators=100):
    logger = get_run_logger()

    logger.info("Starting model training")

    x_train, x_test, y_train, y_test = task_prepare_data(fit_scaler=True)

    model, run_id = task_train_model(x_train, y_train, n_estimators)

    task_save_model(model)

    accuracy = task_evaluate_model(model, x_test, y_test, run_id)

    logger.info(f"MLflow run ID: {run_id}")
    logger.info("Training finished successfully")

    return accuracy


# ==========================================
# FLOW 3 : EVALUATION
# ==========================================


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    logger = get_run_logger()

    logger.info("Starting model evaluation")

    _, x_test, _, y_test = task_prepare_data(fit_scaler=False)

    model = task_load_model()

    accuracy = task_evaluate_model(model, x_test, y_test)

    logger.info("Evaluation finished successfully")

    return accuracy


# ==========================================
# FLOW 4 : PREDICTION
# ==========================================


@flow(name="api", log_prints=True)
def flow_api():
    task_start_api()


@flow(name="predict", log_prints=True)
def flow_predict():
    logger = get_run_logger()

    logger.info("Starting predictions")

    _, x_test, _, _ = task_prepare_data(fit_scaler=False)

    predictions = task_predict(x_test)

    output_path = task_save_predictions(predictions)

    logger.info("Prediction flow finished successfully")

    return output_path


# ==========================================
# FLOW 5 : CONTROLE DU CODE
# ==========================================


@flow(name="code", log_prints=True)
def flow_code():
    logger = get_run_logger()

    logger.info("Starting code verification")

    task_format()
    task_quality()
    task_security()
    task_tests()

    logger.info("Code verification finished successfully")


# ==========================================
# FLOW 6 : INSTALLATION
# ==========================================


@flow(name="install", log_prints=True)
def flow_install():
    task_install()


# ==========================================
# FLOW 7 : NETTOYAGE
# ==========================================


@flow(name="clean", log_prints=True)
def flow_clean():
    task_clean()


@flow(name="ui", log_prints=True)
def flow_ui():
    task_start_ui()


# ==========================================
# EXECUTION DEPUIS LE TERMINAL
# ==========================================


def main():
    flows = {
        "all": flow_all,
        "train": flow_train,
        "evaluate": flow_evaluate,
        "predict": flow_predict,
        "api": flow_api,
        "code": flow_code,
        "install": flow_install,
        "clean": flow_clean,
        "ui": flow_ui,
    }

    parser = argparse.ArgumentParser(description="MLOps Pipeline with Prefect")

    parser.add_argument(
        "--flow",
        choices=list(flows.keys()),
        required=True,
        help="Select the flow to execute",
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in Random Forest",
    )

    args = parser.parse_args()

    if args.flow in ("train", "all"):
        if args.n_estimators <= 0:
            parser.error("--n-estimators must be positive")

        flows[args.flow](n_estimators=args.n_estimators)
    else:
        flows[args.flow]()


if __name__ == "__main__":
    main()
