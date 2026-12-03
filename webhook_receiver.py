import os
import hmac
import hashlib

from fastapi import FastAPI, Request, HTTPException
from prefect.client.orchestration import get_client

# ==========================================
# CONFIGURATION
# ==========================================

app = FastAPI(title="MLOps GitHub Webhook")

WEBHOOK_SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET")

DEPLOYMENT_NAME = "code/ml-pipeline-code"

EXPECTED_REPOSITORY = "hayfatouzi/hayfa-touzi-4das_i14-ml_project"

EXPECTED_BRANCH = "refs/heads/main"


# ==========================================
# VERIFICATION DE LA CONFIGURATION
# ==========================================

if not WEBHOOK_SECRET:
    raise RuntimeError("GITHUB_WEBHOOK_SECRET is missing")


# ==========================================
# VERIFICATION DE LA SIGNATURE GITHUB
# ==========================================


def verify_signature(payload, signature):

    if not signature:
        return False

    expected_signature = (
        "sha256="
        + hmac.new(
            WEBHOOK_SECRET.encode("utf-8"),
            payload,
            hashlib.sha256,
        ).hexdigest()
    )

    return hmac.compare_digest(
        expected_signature,
        signature,
    )


# ==========================================
# ENDPOINT DE VERIFICATION
# ==========================================


@app.get("/")
def health_check():

    return {
        "status": "online",
        "service": "GitHub Webhook Receiver",
    }


# ==========================================
# RECEPTION DU WEBHOOK GITHUB
# ==========================================


@app.post("/webhook")
async def github_webhook(request: Request):

    # Recuperation du contenu brut
    payload = await request.body()

    # Recuperation de la signature
    signature = request.headers.get("X-Hub-Signature-256")

    # Verification de l'authenticite
    if not verify_signature(payload, signature):
        raise HTTPException(
            status_code=403,
            detail="Invalid GitHub signature",
        )

    # Identification de l'evenement
    event = request.headers.get("X-GitHub-Event")

    # Test de connexion GitHub
    if event == "ping":
        return {"status": "pong"}

    # Accepter uniquement les push
    if event != "push":
        return {
            "status": "ignored",
            "reason": "Not a push event",
        }

    # Recuperation des donnees JSON
    data = await request.json()

    # Verification du repository
    repository = data.get("repository", {}).get("full_name")

    if repository != EXPECTED_REPOSITORY:
        raise HTTPException(
            status_code=403,
            detail="Unexpected repository",
        )

    # Verification de la branche
    if data.get("ref") != EXPECTED_BRANCH:
        return {
            "status": "ignored",
            "reason": "Not the main branch",
        }

    # Ignorer la suppression de branche
    if data.get("deleted"):
        return {
            "status": "ignored",
            "reason": "Branch deleted",
        }

    # Identification de la livraison
    delivery_id = request.headers.get("X-GitHub-Delivery")

    if not delivery_id:
        raise HTTPException(
            status_code=400,
            detail="Missing delivery ID",
        )

    # Connexion a Prefect
    try:

        async with get_client() as client:

            deployment = await client.read_deployment_by_name(DEPLOYMENT_NAME)

            flow_run = await client.create_flow_run_from_deployment(
                deployment.id,
                idempotency_key=delivery_id,
            )

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail="Unable to trigger Prefect deployment",
        ) from exc

    # Confirmation du declenchement
    return {
        "status": "triggered",
        "deployment": DEPLOYMENT_NAME,
        "flow_run_id": str(flow_run.id),
        "commit": data.get("after"),
    }
