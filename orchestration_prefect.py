import importlib

from prefect import flow, get_run_logger

from git_sync import task_git_update

# ==========================================
# SYNCHRONISATION ET CHARGEMENT DU PIPELINE
# ==========================================


def load_updated_pipeline():
    logger = get_run_logger()

    # Synchronisation avec GitHub
    commit = task_git_update()

    logger.info(f"Executing commit: {commit}")

    # Actualisation des caches d'importation
    importlib.invalidate_caches()

    # Chargement du pipeline apres Git pull
    pipeline = importlib.import_module("pipeline_prefect")

    return pipeline


# ==========================================
# FLOW 1 : ALL
# ==========================================


@flow(name="all", log_prints=True)
def flow_all():
    pipeline = load_updated_pipeline()

    return pipeline.flow_all.fn()


# ==========================================
# FLOW 2 : TRAIN
# ==========================================


@flow(name="train", log_prints=True)
def flow_train():
    pipeline = load_updated_pipeline()

    return pipeline.flow_train.fn()


# ==========================================
# FLOW 3 : PREDICT
# ==========================================


@flow(name="predict", log_prints=True)
def flow_predict():
    pipeline = load_updated_pipeline()

    return pipeline.flow_predict.fn()


# ==========================================
# FLOW 4 : EVALUATE
# ==========================================


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    pipeline = load_updated_pipeline()

    return pipeline.flow_evaluate.fn()


# ==========================================
# FLOW 5 : INSTALL
# ==========================================


@flow(name="install", log_prints=True)
def flow_install():
    pipeline = load_updated_pipeline()

    return pipeline.flow_install.fn()


# ==========================================
# FLOW 6 : CLEAN
# ==========================================


@flow(name="clean", log_prints=True)
def flow_clean():
    pipeline = load_updated_pipeline()

    return pipeline.flow_clean.fn()


# ==========================================
# FLOW 7 : CODE
# ==========================================


@flow(name="code", log_prints=True)
def flow_code():
    pipeline = load_updated_pipeline()

    return pipeline.flow_code.fn()
