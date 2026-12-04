#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MAIN="$1"; INTERVENTIONS="$2"; OUT="$3"; shift 3
PY="${PYTHON:-python}"

"$PY" scripts/build_turn_table.py --results "$MAIN" --out "$OUT/turns.csv"
"$PY" scripts/analyze_main.py --turns "$OUT/turns.csv" --out "$OUT/main" "$@"
"$PY" scripts/analyze_behavior.py --turns "$OUT/turns.csv" --out "$OUT/behavior" "$@"
"$PY" scripts/analyze_manipulation.py --results "$MAIN" --out "$OUT/manipulation" "$@"
if [ "$INTERVENTIONS" != "none" ]; then
    CASE_IDS="${CASE_IDS:-data/intervention_case_ids.json}"
    "$PY" scripts/analyze_interventions.py --main-results "$MAIN" --intervention-results "$INTERVENTIONS" \
        --case-ids "$CASE_IDS" --out "$OUT/interventions" "$@"
fi
"$PY" scripts/make_figures.py --analysis "$OUT" --out "$OUT/figures"
