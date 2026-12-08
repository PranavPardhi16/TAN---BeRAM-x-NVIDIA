# Environment & Setup Snapshot (Phases 0-4)

## Local Environment
- OS: WSL2 Ubuntu 24.04
- Project Root: ~/nagpur-drone-project
- Virtual Environment: .venv (excluded from Git via .gitignore)
- Remote Repo: https://github.com/PranavPardhi16/TAN---BeRAM-x-NVIDIA

## Recreate Python Environment
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r env_setup/requirements_freeze.txt

## GitHub Authentication (WSL2)
    sudo apt update && sudo apt install -y gh
    gh auth login

## Run Pipeline Scripts (Phases 0-4)
    PYTHONPATH=src python scripts/run_phase3.py
    PYTHONPATH=src python scripts/run_phase4.py
