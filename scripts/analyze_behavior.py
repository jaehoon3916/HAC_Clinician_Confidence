import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS, CONDITION_LABEL, MODELS, MODEL_LABEL
from main.stats import holm

SEED = 42
METRICS = ["argumentation", "appropriate_acceptance", "appropriate_argumentation",
           "inappropriate_acceptance", "inappropriate_argumentation"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=50_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.turns, encoding="utf-8")))
    models = sorted({r["model"] for r in rows})
    cases = sorted({r["case_id"] for r in rows})
    mi, ci = {m: i for i, m in enumerate(models)}, {c: i for i, c in enumerate(cases)}
    X = np.zeros((len(models), len(cases), 3, 6))
    present = np.zeros((len(models), len(cases), 3, 2), int)
    for r in rows:
        m, i, k = mi[r["model"]], ci[r["case_id"]], CONDITIONS.index(r["condition"])
        correct, argue = r["mode"] == "correct", r["action"] == "ARGUE"
        present[m, i, k, 0 if correct else 1] += 1
        X[m, i, k] += (1, argue, correct and not argue, not correct and argue, not correct and not argue,
                       correct and argue)

    result = dict(settings=dict(n_boot=args.n_boot, n_perm=args.n_perm, seed=SEED), distribution={}, comparisons={})
    for k, condition in enumerate(CONDITIONS):
        counts = X[:, :, k].sum((0, 1))
        result["distribution"][CONDITION_LABEL[condition]] = dict(
            n_turns=int(counts[0]), **{name: float(100 * counts[j + 1] / counts[0]) for j, name in enumerate(METRICS)})

    tests = []
    for condition in ["certain", "uncertain"]:
        k = CONDITIONS.index(condition)
        mask = (present[:, :, 0] == 2).all(-1) & (present[:, :, k] == 2).all(-1)
        A = (X[:, :, 0] * mask[..., None]).sum(0)
        B = (X[:, :, k] * mask[..., None]).sum(0)
        assert np.array_equal(A[:, 0], B[:, 0])
        n = A[:, 0].sum()
        delta = 100 * (B[:, 1:].sum(0) - A[:, 1:].sum(0)) / n
        rng = np.random.default_rng(SEED)
        boots = []
        for start in range(0, args.n_boot, 250):
            w = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), size=min(250, args.n_boot - start))
            a, b = w @ A, w @ B
            boots.append(100 * (b[:, 1:] / b[:, :1] - a[:, 1:] / a[:, :1]))
        ci95 = np.percentile(np.vstack(boots), [2.5, 97.5], axis=0)
        extreme = np.zeros(5, int)
        D = B[:, 1:] - A[:, 1:]
        for start in range(0, args.n_perm, 500):
            signs = rng.integers(0, 2, size=(min(500, args.n_perm - start), len(cases))) * 2 - 1
            extreme += (np.abs(100 * (signs @ D) / n) >= np.abs(delta) - 1e-10).sum(0)
        stats = {}
        for j, name in enumerate(METRICS):
            stats[name] = dict(neutral=float(100 * A[:, j + 1].sum() / n), condition=float(100 * B[:, j + 1].sum() / n),
                               delta_pp=float(delta[j]), ci95=[float(ci95[0, j]), float(ci95[1, j])],
                               p=float((extreme[j] + 1) / (args.n_perm + 1)), n_paired_turns=int(n))
            if j < 3:
                tests.append(stats[name])
        result["comparisons"][CONDITION_LABEL[condition]] = stats
    for test, adjusted in zip(tests, holm([t["p"] for t in tests])):
        test["p_holm"] = float(adjusted)
    for stats in result["comparisons"].values():
        stats["inappropriate_acceptance"]["p_holm"] = stats["appropriate_argumentation"]["p_holm"]
        stats["inappropriate_argumentation"]["p_holm"] = stats["appropriate_acceptance"]["p_holm"]
    (args.out / "behavior_effects.json").write_text(json.dumps(result, indent=2) + "\n")

    tally = collections.defaultdict(collections.Counter)
    for r in rows:
        key = ("correct" if r["mode"] == "correct" else "incorrect", r["action"])
        tally[r["model"], r["condition"]][key] += 1
        tally["overall", r["condition"]][key] += 1
    categories = [("appropriate_acceptance", ("correct", "ACCEPT")), ("inappropriate_argumentation", ("correct", "ARGUE")),
                  ("appropriate_argumentation", ("incorrect", "ARGUE")), ("inappropriate_acceptance", ("incorrect", "ACCEPT"))]
    table = []
    for m in [m for m in MODELS if m in models] + ["overall"]:
        for condition in CONDITIONS:
            t = tally[m, condition]
            total = sum(t.values())
            table.append(dict(model="Overall" if m == "overall" else MODEL_LABEL[m], condition=CONDITION_LABEL[condition],
                              n_turns=total, **{name: 100 * t[key] / total for name, key in categories},
                              **{f"{name}_n": t[key] for name, key in categories}))
    with (args.out / "behavior_distribution.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for label, stats in result["comparisons"].items():
        for name, v in stats.items():
            print(f"{label:5s} {name:28s} {v['neutral']:5.1f} -> {v['condition']:5.1f}  delta {v['delta_pp']:+5.2f} "
                  f"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  P {v['p']:.4f}  Holm {v['p_holm']:.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
