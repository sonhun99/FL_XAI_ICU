#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ENV_NAME="${1:-fl_revision_$(date +%Y%m%d_%H%M%S)}"
# A fresh environment preserves existing Anaconda installations.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create --name "$ENV_NAME" python=3.10.20 pip -y
conda activate "$ENV_NAME"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements_ubuntu.txt
python ubuntu_preflight.py
printf '\n환경 준비 완료: conda activate %s\n' "$ENV_NAME"
