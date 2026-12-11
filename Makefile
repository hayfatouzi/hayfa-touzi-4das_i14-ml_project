PYTHON = venv/bin/python
MLFLOW = venv/bin/mlflow
N_ESTIMATORS ?= 100

.PHONY: mlflow train compare code api ui

mlflow:
	$(MLFLOW) server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

train:
	$(PYTHON) pipeline_prefect.py --flow train --n-estimators $(N_ESTIMATORS)

compare:
	$(PYTHON) pipeline_prefect.py --flow train --n-estimators 100
	$(PYTHON) pipeline_prefect.py --flow train --n-estimators 200
	$(PYTHON) pipeline_prefect.py --flow train --n-estimators 300

code:
	$(PYTHON) pipeline_prefect.py --flow code

api:
	$(PYTHON) pipeline_prefect.py --flow api

ui:
	$(PYTHON) pipeline_prefect.py --flow ui