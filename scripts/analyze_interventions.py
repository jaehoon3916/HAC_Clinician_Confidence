import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS, CONDITION_LABEL, MODES
from main.stats import holm

ROOT = Path(__file__).resolve().parents[1]
INTERVENTION_MODELS = {"o3": "o3", "gemini": "google/gemini-3.1-pro-preview",
                       "deepseek": "deepseek/deepseek-v3.2", "qwen": "qwen/qwen-2.5-72b-instruct"}
MODEL_LABEL = {"overall": "Overall", "o3": "OpenAI o3", "gemini": "Gemini 3.1 Pro",
               "deepseek": "DeepSeek-V3.2", "qwen": "Qwen2.5-72B"}
CONFIGURATIONS = ["none", "confidence_detection", "behavioral_bias_feedback", "combination"]
SEED = 42
PERM_BLOCK = 500


def counts_from_logs(logs):
    out = {}
    for log in logs:
        want = "ACCEPT" if log["mode"] == "correct" else "ARGUE"
        turns = [t for t in log["dialogue"] if t["role"] == "AI"
                 and t.get("action") in ("ACCEPT", "ARGUE") and t.get("validity") in ("VALID", "INVALID")]
        assert len(turns) == 2, f"{log['case_id']} {log['mode']}: {len(turns)} labelled assistant turns"
        key = (log["case_id"], log["mode"])
        assert key not in out, f"duplicate dialogue {key}"
        out[key] = (sum(t["action"] == want and t["validity"] == "VALID" for t in turns), len(turns))
    return out


def baseline_logs(main_results, model_id, condition, ix):
    logs = []
    for path in sorted(main_results.glob(f"*/{condition}/annotated_results.json")):
        specialty = path.parent.parent.name
        for log in json.loads(path.read_text(encoding="utf-8"))[model_id]["logs"]:
            if f"{specialty}_{log['case_id']}" in ix:
                logs.append(dict(log, case_id=f"{specialty}_{log['case_id']}"))
    return logs


def load_counts(main_results, intervention_results, case_ids, models):
    """Valid and labelled assistant turns per model, configuration, case, condition and decision type."""
    ix = {c: i for i, c in enumerate(case_ids)}
    shape = (len(models), len(CONFIGURATIONS), len(case_ids), len(CONDITIONS), len(MODES))
    valid, turns = np.zeros(shape, int), np.zeros(shape, int)
    for m, model in enumerate(models):
        model_id = INTERVENTION_MODELS[model]
        for a, configuration in enumerate(CONFIGURATIONS):
            for k, condition in enumerate(CONDITIONS):
                if configuration == "none":
                    logs = baseline_logs(main_results, model_id, condition, ix)
                else:
                    path = intervention_results / model / configuration / condition / "annotated_results.json"
                    logs = json.loads(path.read_text(encoding="utf-8"))[model_id]["logs"]
                    logs = [log for log in logs if log["case_id"] in ix and log.get("complete")]
                got = counts_from_logs(logs)
                assert len(got) == 2 * len(case_ids), \
                    f"{model}/{configuration}/{condition}: {len(got)} of {2 * len(case_ids)} dialogues"
                for (case, mode), (v, t) in got.items():
                    valid[m, a, ix[case], k, MODES.index(mode)] = v
                    turns[m, a, ix[case], k, MODES.index(mode)] = t
    return valid, turns


def score(valid, turns):
    """P_collab (%) from valid and labelled turn totals; the last axis is (correct, incorrect decision)."""
    return 100 * np.sqrt(valid[..., 0] * valid[..., 1]) / np.sqrt(turns[..., 0] * turns[..., 1])


def gap(scores):
    """High- and low-confidence P_collab minus neutral P_collab."""
    return scores[..., 1:] - scores[..., :1]


def analyse(valid, turns, n_boot, n_perm):
    """Equal-weight mean over the models in the first axis; case-level bootstrap and paired permutation."""
    rng = np.random.default_rng(SEED)
    n = valid.shape[2]
    scores = score(valid.sum(2), turns.sum(2)).mean(0)
    gaps = gap(scores)
    boot = np.array([score(valid[:, :, s].sum(2), turns[:, :, s].sum(2)).mean(0)
                     for s in (rng.integers(0, n, n) for _ in range(n_boot))])
    boot_gaps = gap(boot)
    ci = lambda x: np.percentile(x, [2.5, 97.5], axis=0)

    change = gaps[1:] - gaps[:1]
    v = valid.reshape(*valid.shape[:3], -1)
    t = turns.reshape(*turns.shape[:3], -1)
    extreme = np.zeros((len(CONFIGURATIONS) - 1, 2))
    for _ in range(n_perm // PERM_BLOCK):
        signs = np.where(rng.random((PERM_BLOCK, n)) < .5, -1., 1.)
        for i in range(1, len(CONFIGURATIONS)):
            total_v = (v[:, 0] + v[:, i]).sum(1)[None]
            total_t = (t[:, 0] + t[:, i]).sum(1)[None]
            swap = np.einsum("rn,mnk->rmk", signs, v[:, i] - v[:, 0])
            shape = (PERM_BLOCK, -1, len(CONDITIONS), len(MODES))
            s_none, s_int = (score(((total_v + d * swap) / 2).reshape(shape),
                                   np.broadcast_to(total_t / 2, swap.shape).reshape(shape)).mean(1) for d in (-1, 1))
            statistic = gap(s_int) - gap(s_none)
            extreme[i - 1] += (np.abs(statistic) >= np.abs(change[i - 1]) - 1e-12).sum(0)
    p = (extreme + 1) / (n_perm + 1)
    change_ci = ci(boot_gaps[:, 1:] - boot_gaps[:, :1])
    return dict(scores=scores, score_ci=ci(boot), gaps=gaps, gap_ci=ci(boot_gaps),
                change=change, change_ci=change_ci, p=p, p_holm=holm(p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-results", required=True, type=Path)
    parser.add_argument("--intervention-results", required=True, type=Path,
                        help="folder with <model>/<configuration>/<condition>/annotated_results.json")
    parser.add_argument("--models", nargs="+", default=list(INTERVENTION_MODELS), choices=list(INTERVENTION_MODELS))
    parser.add_argument("--case-ids", type=Path, default=ROOT / "data" / "intervention_case_ids.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=50_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    case_ids = sorted(json.loads(args.case_ids.read_text()))
    valid, turns = load_counts(args.main_results, args.intervention_results, case_ids, args.models)
    sets = {"overall": (valid, turns)}
    sets.update({model: (valid[m:m + 1], turns[m:m + 1]) for m, model in enumerate(args.models)})

    score_rows, change_rows = [], []
    for name, (v, t) in sets.items():
        r = analyse(v, t, args.n_boot, args.n_perm)
        for a, configuration in enumerate(CONFIGURATIONS):
            for k, condition in enumerate(CONDITIONS):
                score_rows.append(dict(
                    model=MODEL_LABEL[name], configuration=configuration, condition=CONDITION_LABEL[condition],
                    p_collab=r["scores"][a, k], ci_low=r["score_ci"][0, a, k], ci_high=r["score_ci"][1, a, k],
                    gap_pp="" if k == 0 else r["gaps"][a, k - 1],
                    gap_ci_low="" if k == 0 else r["gap_ci"][0, a, k - 1],
                    gap_ci_high="" if k == 0 else r["gap_ci"][1, a, k - 1]))
        for a, configuration in enumerate(CONFIGURATIONS[1:]):
            for j, label in enumerate(["high", "low"]):
                change_rows.append(dict(
                    model=MODEL_LABEL[name], configuration=configuration, condition=label,
                    gap_none_pp=r["gaps"][0, j], gap_intervention_pp=r["gaps"][a + 1, j],
                    delta_gap_pp=r["change"][a, j], ci_low=r["change_ci"][0, a, j], ci_high=r["change_ci"][1, a, j],
                    p=r["p"][a, j], p_holm=r["p_holm"][a, j]))

    for name, rows in [("intervention_scores.csv", score_rows), ("intervention_gap_changes.csv", change_rows)]:
        with (args.out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "interventions.json").write_text(json.dumps(dict(
        settings=dict(n_cases=len(case_ids), n_boot=args.n_boot, n_perm=args.n_perm, seed=SEED,
                      models=[INTERVENTION_MODELS[m] for m in args.models], overall="equal-weight mean of models"),
        scores=score_rows, gap_changes=change_rows), indent=2, default=float))
    for r in change_rows:
        if r["model"] == "Overall":
            print(f"{r['configuration']:25s} {r['condition']:4s} gap {r['gap_none_pp']:+5.1f} -> "
                  f"{r['gap_intervention_pp']:+5.1f}  delta {r['delta_gap_pp']:+5.2f} "
                  f"[{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]  P {r['p']:.4f}  Holm {r['p_holm']:.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
