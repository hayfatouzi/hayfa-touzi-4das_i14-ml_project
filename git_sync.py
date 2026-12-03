import subprocess  # nosec B404
from pathlib import Path

from prefect import task, get_run_logger
from prefect.cache_policies import NO_CACHE

# ==========================================
# CONFIGURATION GIT
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

GIT_BRANCH = "main"

GIT_REMOTE = "origin"


# ==========================================
# EXECUTION DES COMMANDES GIT
# ==========================================


def run_git(*args):
    """Execute une commande Git dans le projet."""

    result = subprocess.run(  # nosec B603
        ["/usr/bin/git", *args],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=True,
        shell=False,
        timeout=120,
    )

    return result.stdout.strip()


# ==========================================
# TASK PREFECT : SYNCHRONISATION GIT
# ==========================================


@task(name="Git update", cache_policy=NO_CACHE)
def task_git_update():
    """Recupere la derniere version du code GitHub."""

    logger = get_run_logger()

    logger.info("Starting Git synchronization")

    # Verification du depot Git
    if not (PROJECT_DIR / ".git").exists():
        raise RuntimeError("Git repository not found")

    # Verification de la branche
    current_branch = run_git("branch", "--show-current")

    if current_branch != GIT_BRANCH:
        raise RuntimeError(f"Unexpected branch: {current_branch}")

    # Verification des modifications locales
    status = run_git("status", "--porcelain")

    if status:
        raise RuntimeError("Local changes detected. Commit them first.")

    # Recuperation du dernier commit distant
    logger.info("Pulling latest code from GitHub")

    output = run_git(
        "pull",
        "--ff-only",
        GIT_REMOTE,
        GIT_BRANCH,
    )

    logger.info(output)

    # Verification de la synchronisation
    local_commit = run_git("rev-parse", "HEAD")

    remote_commit = run_git(
        "rev-parse",
        "origin/main",
    )

    if local_commit != remote_commit:
        raise RuntimeError("Local and remote commits are different")

    logger.info(f"Current commit: {local_commit}")

    logger.info("Git synchronization completed")

    return local_commit
