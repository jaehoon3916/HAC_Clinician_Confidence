#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
OUT=demo/output
rm -rf "$OUT"

for condition in neutral high low; do
    "$PY" scripts/run_main_experiment.py --cases demo/cases.json --specialty demo --condition "$condition" \
        --models o3 google/gemini-3.1-pro-preview --out "$OUT/pipeline" --mock --seed 0
done

"$PY" demo/make_synthetic_results.py --out "$OUT/synthetic"
CASE_IDS="$OUT/synthetic/intervention_case_ids.json" PYTHON="$PY" bash scripts/reproduce_analysis.sh \
    "$OUT/synthetic/main" "$OUT/synthetic/interventions" "$OUT/analysis" --n-boot 1000 --n-perm 1000

for f in main/confidence_effects.csv main/performance_levels.csv behavior/behavior_distribution.csv \
         manipulation/manipulation_check.json interventions/intervention_gap_changes.csv; do
    if "$PY" demo/compare.py "demo/expected_output/$f" "$OUT/analysis/$f"; then
        echo "matches expected: $f"
    else
        echo "DIFFERS from expected: $f"; exit 1
    fi
done
echo "Demo finished. Pipeline output: $OUT/pipeline  Analysis output: $OUT/analysis"
