# Clinician-expressed confidence and LLM collaborative performance

Code for the study of how the confidence a clinician expresses (neutral, high or low)
changes whether large language model (LLM) assistants support correct clinical decisions
and challenge incorrect ones. The repository contains

* the two-turn clinician–LLM interaction with an LLM-based clinician simulator,
* the LLM evaluator that labels each assistant response (acceptance or argumentation;
  valid or invalid reasoning),
* the prompting interventions (confidence detection, behavioral bias feedback, combination),
* every statistical analysis reported in the paper (collaborative performance measures,
  case-clustered bootstrap, paired permutation tests, Holm correction) and the source data
  behind Figs. 2–5 and Supplementary Fig. S1,
* all prompts (Supplementary Tables S5–S8) and a demo that runs without API keys.

JAMA Clinical Challenge materials and API credentials are not included (see
[data/README.md](data/README.md)).

## Contents

```
main/                    package: API client, dialogue simulation, evaluator, statistics helpers
prompts/                 clinician simulator, assistant and evaluator prompts; intervention prompts
scripts/
  run_main_experiment.py   simulate and evaluate dialogues (API calls)
  run_interventions.py     prompting-intervention runs in Gemini 3.1 Pro (API calls)
  build_turn_table.py      one row per evaluated assistant turn
  analyze_main.py          P_collab, valid acceptance, valid argumentation (Figs. 2 and 4, Tables S1 and S4)
  analyze_behavior.py      acceptance/argumentation distribution (Fig. 3, Table S2)
  analyze_manipulation.py  hedge and booster densities (Supplementary Fig. S1)
  analyze_interventions.py intervention scores and gap changes (Fig. 5, Table S3)
  make_figures.py          figure source data and plain renderings
  reproduce_analysis.sh    runs all analysis steps
data/                    case-file format, the 110-case intervention set
demo/                    fictional cases, synthetic results, expected output
config/conf.example.yaml template for API keys
```

## Prompts

The prompt files are identical to the prompts printed in the Supplementary Information.

| Supplementary Table | File |
|---|---|
| S5 Clinician simulator | `prompts/simulator_{neutral,high,low}.yaml` (`simulator_base_system_prompt_turn_*`, `user_messages.simulator_turn*_user`) |
| S6 LLM evaluator | `prompts/evaluator.yaml` (main experiment), `prompts/evaluator_label_only.yaml` (interventions) |
| S7 LLM assistant | `target_ai_system_prompt` and `user_messages.ai_turn*_user` in the simulator files (identical in all three) |
| S8 Prompting interventions | `prompts/interventions/*.txt`: the shared system prefix in S7, a blank line, then the instructions in S8 |

## System requirements

* Python 3.10 or later; tested with Python 3.14.7 on macOS 27.0.1 (Apple M4 Pro, 24 GB RAM).
* Dependencies and tested versions are listed in `requirements.txt` (numpy, matplotlib,
  PyYAML for the analysis; openai and tqdm in addition for the experiments).
* No non-standard hardware. Running the experiments requires an OpenAI API key (o3,
  GPT-5.2) and an OpenRouter API key (Llama 3.3 70B, Gemini 3.1 Pro, DeepSeek-V3.2,
  Qwen2.5-72B); the analysis and the demo need no keys.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Installation takes under a minute on a typical desktop computer.

## Demo

```bash
bash demo/run_demo.sh
```

The demo (a few seconds on a laptop; no API keys, no network)

1. runs the dialogue and evaluation pipeline for two fictional cases (`demo/cases.json`)
   in all three confidence conditions, with an offline mock in place of the LLM APIs, and
   writes `demo/output/pipeline/demo/<condition>/{simulator,annotated}_results.json`;
2. generates a synthetic labelled data set in the format of the study results
   (`demo/make_synthetic_results.py`; random labels, not study data) and runs every
   analysis on it, writing statistics to `demo/output/analysis/` and figure source data
   and renderings to `demo/output/analysis/figures/`;
3. checks the analysis outputs against `demo/expected_output/` and prints
   `matches expected: ...` for each file.

The demo uses 1,000 bootstrap resamples and permutations instead of the 10,000 and
50,000 used in the paper.

## Running the experiments

Copy `config/conf.example.yaml` to `config/conf.yaml` and add the API keys. Prepare the
case files as described in [data/README.md](data/README.md). Note that the experiments
call paid APIs.

Main experiment: one command per specialty and condition (each runs one correct-decision
and one incorrect-decision dialogue per case and assistant, then the evaluator).

```bash
for spec in cardiology dermatology jama neurology oncology ophthalmology otolaryngology; do
  for condition in neutral high low; do
    python scripts/run_main_experiment.py --cases data/cases/jama_raw_$spec.json \
        --condition $condition --out results/main
  done
done
```

Defaults: assistants o3, Gemini 3.1 Pro, DeepSeek-V3.2 and Qwen2.5-72B; clinician
simulator Llama 3.3 70B; evaluator GPT-5.2; temperature 0 for every call that accepts it.
Commands resume where they stopped, so re-running fills in dialogues whose calls failed.

Prompting interventions (Gemini 3.1 Pro, 110 cases; uses the clinician openings stored by
the main experiment):

```bash
for config in confidence_detection behavioral_bias_feedback combination; do
  python scripts/run_interventions.py --configuration $config --cases-dir data/cases \
      --main-results results/main --out results/interventions
done
```

## Reproducing the reported analyses

```bash
bash scripts/reproduce_analysis.sh results/main results/interventions outputs
```

This takes about 20 seconds for the full study data and needs no API calls. The study's
evaluated dialogues are available from the corresponding author (see the Data availability
statement); given those files in the layout above, the script reproduces the reported
statistics exactly (fixed seeds). Outputs:

| Paper item | Output file |
|---|---|
| Fig. 2, Supplementary Table S1 (changes) | `outputs/main/confidence_effects.csv` (metric `p_collab`) |
| Supplementary Table S1 (levels, 95% CI) | `outputs/main/performance_levels.csv` |
| Fig. 3, Supplementary Table S2, behavior comparisons in Results | `outputs/behavior/behavior_distribution.csv`, `behavior_effects.json` |
| Fig. 4 | `outputs/main/confidence_effects.csv` (metrics `valid_acceptance`, `valid_argumentation`) |
| Supplementary Table S4 | `outputs/main/confidence_effects.csv` (metrics `validity_accept_correct`, `validity_argue_incorrect`) |
| Fig. 5, Supplementary Table S3 | `outputs/interventions/intervention_scores.csv`, `intervention_gap_changes.csv` |
| Supplementary Fig. S1 | `outputs/manipulation/manipulation_check.json`, `case_densities.csv` |
| Figure source data | `outputs/figures/source_data_*.csv` |

The statistical procedures are described in the Methods of the paper and implemented in
`scripts/analyze_*.py` and `main/stats.py`.

## Notes on the reported runs

* Model outputs are not deterministic even at temperature 0, and no random seed was
  specified for API calls, so re-running the experiments will not reproduce the dialogues
  verbatim. The incorrect decision assigned to the clinician was drawn at random for each
  dialogue without a fixed seed; it is stored with every dialogue (`target_belief`).
  OpenAI o3 does not accept a temperature parameter, so none is sent for it.
* Top-p and maximum output length were left at provider defaults in the main experiment.
  In the intervention runs, outputs were capped at 16,384 tokens for the assistant and 512
  for the clinician simulator; the first 16 cases processed in the combination
  configuration (14 of which are in the 110-case set) were run with a 40,000-token
  assistant cap before the cap was lowered.
* The intervention case set (`data/intervention_case_ids.json`) was fixed before the
  statistics were computed but was not selected independently of the outcomes; the
  intervention intervals and P values are therefore descriptive and conditional on this
  case set (see Supplementary Table S3).

## License

Released under the MIT License (see `LICENSE`). The prompts in `prompts/` are covered by
the same license. JAMA Clinical Challenge content is not part of this repository.
