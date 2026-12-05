#!/usr/bin/env bash
#
# One-command reproduction of the entire CSE431 Flood Risk project.
#
#   ./scripts/run_all.sh            # full pipeline
#   ./scripts/run_all.sh --quick    # fast smoke test
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
if [[ -x ".venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
fi

echo "Using interpreter: $($PY -V)"

# 1. dependencies -------------------------------------------------------
if [[ ! -x ".venv/bin/python" ]]; then
  echo ">> creating virtual environment"
  $PY -m venv .venv
  PY="$ROOT/.venv/bin/python"
fi
echo ">> installing requirements"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt

# 2. dataset ------------------------------------------------------------
echo ">> ensuring the dataset is present"
"$PY" - <<'PYCODE'
from src.data_loader import load_canonical
df = load_canonical()
print(f"   dataset ready: {df.shape[0]:,} rows x {df.shape[1]} columns")
PYCODE

# 3. pipeline -----------------------------------------------------------
echo ">> running the pipeline"
"$PY" scripts/run_all.py "$@"

# 4. deliverables -------------------------------------------------------
echo ">> building the report and the slides"
"$PY" scripts/build_report.py
"$PY" scripts/build_slides.py

echo
echo "=============================================================="
echo " Done. Deliverables:"
echo "   report : reports/CSE431_Flood_Risk_Report.pdf"
echo "   slides : slides/CSE431_Flood_Risk_Slides.pdf"
echo "   app    : streamlit run app/app.py"
echo "=============================================================="
