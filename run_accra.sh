#!/bin/bash
set -e
cd /Users/incognito/Development/gridfail-work/gridfail
[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -q torch pandas pyarrow numpy scipy polars
mkdir -p data/derived
if [ ! -f data/derived/nline_ghana_bins.pkl ]; then
  echo "== building Accra bins =="
  PYTHONPATH=src python scripts/nline_build_bins.py data/raw/nline ghana data/derived/nline_ghana_bins.pkl
fi
echo "== running E3b on all eligible Accra sites =="
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=2 PYTHONPATH=src python -u experiments/e3b.py data/derived/nline_ghana_bins.pkl accra_full
echo "== DONE =="
