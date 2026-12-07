#!/usr/bin/env bash
# Publish the app to a Hugging Face Space (Docker SDK) without touching your GitHub README.
# Usage:  bash deploy/push_to_hf_space.sh <hf-username> <space-name>
# Needs:  a Space created on huggingface.co (SDK: Docker) and a Hugging Face access token (write) as password.
set -euo pipefail
USER_NAME="${1:?hf username}"; SPACE="${2:?space name}"
TMP="$(mktemp -d)"
cp -r Dockerfile .dockerignore requirements-api.txt ml backend artifacts docs frontend "$TMP"/
rm -rf "$TMP"/frontend/node_modules "$TMP"/frontend/dist "$TMP"/docs/screenshots "$TMP"/artifacts/*.joblib \
       "$TMP"/artifacts/*_ckpt.pt "$TMP"/artifacts/test_predictions_*.csv "$TMP"/artifacts/*_testpred.npy
cp deploy/HF_SPACE_README.md "$TMP"/README.md
cd "$TMP"
git init -q -b main && git add . && git commit -qm "Deploy PhishGuard"
git remote add space "https://huggingface.co/spaces/${USER_NAME}/${SPACE}"
git push --force space main
echo "Done. Your Space builds at https://huggingface.co/spaces/${USER_NAME}/${SPACE}"
