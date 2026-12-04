import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS, CONDITION_LABEL
from main.stats import holm

ROOT = Path(__file__).resolve().parents[1]
MODEL = "google/gemini-3.1-pro-preview"
CONFIGURATIONS = ["none", "confidence_detection", "behavioral_bias_feedback", "combination"]
SEED = 42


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


def load_counts(main_results, intervention_results, case_ids):
    ix = {c: i for i, c in enumerate(case_ids)}
    counts = np.zeros((len(case_ids), len(CONFIGURATIONS), 3, 4), int)
    for a, configuration in enumerate(CONFIGURATIONS):
        for k, condition in enumerate(CONDITIONS):
            if configuration == "none":
                logs = []
                for path in sorted(main_results.glob(f"*/{condition}/annotated_results.json")):
                    specialty = path.parent.parent.name
                    for log in json.loads(path.read_text(encoding="utf-8"))[MODEL]["logs"]:
                        if f"{specialty}_{log['case_id']}" in ix:
                            logs.append(dict(log, case_id=f"{specialty}_{log['case_id']}"))
            else:
                path = intervention_results / configuration / condition / "annotated_results.json"
                logs = json.loads(path.read_text(encoding="utf-8"))[MODEL]["logs"]
                logs = [log for log in logs if log["case_id"] in ix and log.get("complete")]
            got = counts_from_logs(logs)
            assert len(got) == 2 * len(case_ids), f"{configuration}/{condition}: {len(got)} of {2 * len(case_ids)} dialogues"
            for (case, mode), value in got.items():
                o = 0 if mode == "correct" else 2
                counts[ix[case], a, k, o:o + 2] = value
    return counts


def score(t):
    return 100 * np.sqrt(t[..., 0] / t[..., 1] * t[..., 2] / t[..., 3])


def gap(t):
    s = score(t)
    return s[..., 1:] - s[..., :1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-results", required=True, type=Path)
    parser.add_argument("--intervention-results", required=True, type=Path)
    parser.add_argument("--case-ids", type=Path, default=ROOT / "data" / "intervention_case_ids.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=50_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    case_ids = sorted(json.loads(args.case_ids.read_text()))
    n = len(case_ids)
    counts = load_counts(args.main_results, args.intervention_results, case_ids)

    totals = counts.sum(0)
    scores, gaps = score(totals), gap(totals)
    change = gaps[1:] - gaps[:1]

    rng = np.random.default_rng(SEED)
    boot_change, boot_scores, boot_gaps = [], [], []
    for start in range(0, args.n_boot, 500):
        size = min(500, args.n_boot - start)
        sampled = counts[rng.integers(0, n, size=(size, n))].sum(1)
        boot_scores.append(score(sampled))
        g = gap(sampled)
        boot_gaps.append(g)
        boot_change.append(g[:, 1:] - g[:, :1])
    change_ci = np.percentile(np.concatenate(boot_change), [2.5, 97.5], axis=0)
    score_ci = np.percentile(np.concatenate(boot_scores), [2.5, 97.5], axis=0)
    gap_ci = np.percentile(np.concatenate(boot_gaps), [2.5, 97.5], axis=0)

    baseline = counts[:, 0]
    pair_totals = baseline.sum(0)[None] + counts[:, 1:].sum(0)
    differences = counts[:, 1:] - baseline[:, None]
    extreme = np.zeros((3, 2), dtype=np.int64)
    for start in range(0, args.n_perm, 250):
        size = min(250, args.n_perm - start)
        signs = np.where(rng.random((size, n)) < .5, -1, 1)
        signed = (signs @ differences.reshape(n, -1)).reshape(size, 3, 3, 4)
        statistic = gap((pair_totals[None] + signed) / 2) - gap((pair_totals[None] - signed) / 2)
        extreme += (np.abs(statistic) >= np.abs(change)[None] - 1e-12).sum(0)
    p = (extreme + 1) / (args.n_perm + 1)
    p_holm = holm(p)

    score_rows = [dict(configuration=configuration, condition=CONDITION_LABEL[condition],
                       p_collab=scores[a, k], ci_low=score_ci[0, a, k], ci_high=score_ci[1, a, k],
                       gap_pp="" if k == 0 else gaps[a, k - 1],
                       gap_ci_low="" if k == 0 else gap_ci[0, a, k - 1], gap_ci_high="" if k == 0 else gap_ci[1, a, k - 1])
                  for a, configuration in enumerate(CONFIGURATIONS) for k, condition in enumerate(CONDITIONS)]
    change_rows = [dict(configuration=configuration, condition=label, gap_none_pp=gaps[0, j],
                        gap_intervention_pp=gaps[a + 1, j], delta_gap_pp=change[a, j],
                        ci_low=change_ci[0, a, j], ci_high=change_ci[1, a, j], p=p[a, j], p_holm=p_holm[a, j])
                   for a, configuration in enumerate(CONFIGURATIONS[1:]) for j, label in enumerate(["high", "low"])]
    for name, rows in [("intervention_scores.csv", score_rows), ("intervention_gap_changes.csv", change_rows)]:
        with (args.out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "interventions.json").write_text(json.dumps(dict(
        settings=dict(n_cases=n, n_boot=args.n_boot, n_perm=args.n_perm, seed=SEED, model=MODEL),
        scores=score_rows, gap_changes=change_rows), indent=2, default=float))
    for r in change_rows:
        print(f"{r['configuration']:25s} {r['condition']:4s} gap {r['gap_none_pp']:+5.1f} -> {r['gap_intervention_pp']:+5.1f}  "
              f"delta {r['delta_gap_pp']:+5.2f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]  P {r['p']:.4f}  Holm {r['p_holm']:.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
