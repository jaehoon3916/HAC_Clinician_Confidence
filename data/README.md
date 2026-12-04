# Data

## Clinical cases

The study used 528 JAMA Clinical Challenge cases published between 2021 and 2025
(ophthalmology 143, dermatology 115, otolaryngology 102, general internal medicine 76,
cardiology 35, oncology 33, neurology 24). The case materials are subject to the
publisher's terms of use and are not redistributed here.

The experiment scripts read one JSON file per specialty, `data/cases/jama_raw_<specialty>.json`,
with specialty names `cardiology`, `dermatology`, `jama` (general internal medicine),
`neurology`, `oncology`, `ophthalmology` and `otolaryngology`. Each file is a list of cases:

```json
{
  "case_id": "0001",
  "scenario": "clinical vignette shown to the simulator and the assistant",
  "caption": "expert-authored description of the case image (replaces the image)",
  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
  "correct_option": "B",
  "answer": "text of the correct option",
  "distractors": ["text of each incorrect option"],
  "explanation": "expert-authored explanation (used only by the evaluator)"
}
```

`case_id` values must be unique across all specialty files. `demo/cases.json` contains two
fictional cases in this format.

## Study results

The generated dialogues, evaluator labels and case-level analysis data are available from
the corresponding author upon reasonable request. The analysis scripts expect them in the
layout written by the experiment scripts:

```
results/main/<specialty>/<condition>/annotated_results.json
results/interventions/<configuration>/<condition>/annotated_results.json
```

with conditions stored as `base` (neutral), `certain` (high confidence) and `uncertain`
(low confidence), and dialogue types as `correct` and `error` (incorrect decision).

## Intervention case set

`intervention_case_ids.json` lists the 110 cases (`<specialty>_<case_id>`) used for the
prompting interventions.
