#!/bin/bash
# Build a folder ready to push to a Hugging Face Space (Docker SDK).
# Usage: bash deploy/make_space.sh [out_dir]   then: cd out_dir && git init && git add . && git commit -m v0 && git push https://huggingface.co/spaces/<user>/gridfail
set -e
OUT=${1:-deploy/space_build}
rm -rf "$OUT" && mkdir -p "$OUT/models"
cp deploy/hf_space/Dockerfile deploy/hf_space/requirements.txt deploy/hf_space/README.md "$OUT/"
cp -r src "$OUT/src" && find "$OUT/src" -name __pycache__ -prune -exec rm -rf {} +
cp models/gridfail-survival-v0.pt "$OUT/models/"
echo "Space folder ready: $OUT ($(du -sh "$OUT" | cut -f1))"
