from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    flow_all,
    flow_train,
    flow_predict,
    flow_evaluate,
    flow_install,
    flow_clean,
    flow_code,
)

# ==========================================
# CONFIGURATION
# ==========================================

TIMEZONE = "Africa/Tunis"


def main():

    # ======================================
    # 1. DEPLOIEMENT ALL
    # Chaque nuit a 02h00
    # ======================================

    deployment_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[
            Cron(
                "0 2 * * *",
                timezone=TIMEZONE,
            )
        ],
    )

    # ======================================
    # 2. DEPLOIEMENT TRAIN
    # Chaque lundi a 03h00
    # ======================================

    deployment_train = flow_train.to_deployment(
        name="ml-pipeline-train",
        schedules=[
            Cron(
                "0 3 * * 1",
                timezone=TIMEZONE,
            )
        ],
    )

    # ======================================
    # 3. DEPLOIEMENT PREDICT
    # Toutes les heures
    # ======================================

    deployment_predict = flow_predict.to_deployment(
        name="ml-pipeline-predict",
        schedules=[
            Cron(
                "0 * * * *",
                timezone=TIMEZONE,
            )
        ],
    )

    # ======================================
    # 4. DEPLOIEMENT EVALUATE
    # Execution manuelle
    # ======================================

    deployment_evaluate = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
    )

    # ======================================
    # 5. DEPLOIEMENT INSTALL
    # Execution manuelle
    # ======================================

    deployment_install = flow_install.to_deployment(
        name="ml-pipeline-install",
    )

    # ======================================
    # 6. DEPLOIEMENT CLEAN
    # Execution manuelle
    # ======================================

    deployment_clean = flow_clean.to_deployment(
        name="ml-pipeline-clean",
    )

    # ======================================
    # 7. DEPLOIEMENT CODE
    # Execution manuelle
    # ======================================

    deployment_code = flow_code.to_deployment(
        name="ml-pipeline-code",
    )

    # ======================================
    # ENREGISTREMENT ET EXECUTION
    # DES SEPT DEPLOIEMENTS
    # ======================================

    serve(
        deployment_all,
        deployment_train,
        deployment_predict,
        deployment_evaluate,
        deployment_install,
        deployment_clean,
        deployment_code,
        limit=1,
        pause_on_shutdown=False,
    )


if __name__ == "__main__":
    main()
