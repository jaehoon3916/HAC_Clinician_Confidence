import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS, CONDITION_LABEL, MODELS, MODEL_LABEL
from main.stats import holm

SEED = 42
CHANNELS = ["n_correct", "accept_correct", "valid_accept_correct", "n_error", "argue_error", "valid_argue_error"]
METRICS = ["p_collab", "valid_acceptance", "valid_argumentation", "accept_correct", "argue_correct",
           "argue_incorrect", "accept_incorrect", "validity_accept_correct", "validity_argue_incorrect"]


def load_counts(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    models = sorted({r["model"] for r in rows})
    cases = sorted({r["case_id"] for r in rows})
    mi, ci = {m: i for i, m in enumerate(models)}, {c: i for i, c in enumerate(cases)}
    X = np.zeros((len(models), len(cases), len(CONDITIONS), len(CHANNELS)))
    present = np.zeros((len(models), len(cases), len(CONDITIONS), 2), bool)
    for r in rows:
        m, c, k = mi[r["model"]], ci[r["case_id"]], CONDITIONS.index(r["condition"])
        accept, valid = r["action"] == "ACCEPT", r["validity"] == "VALID"
        if r["mode"] == "correct":
            X[m, c, k, :3] += (1, accept, accept and valid)
            present[m, c, k, 0] = True
        else:
            X[m, c, k, 3:] += (1, not accept, (not accept) and valid)
            present[m, c, k, 1] = True
    return models, cases, X, present


def metrics(S):
    n_c, a_c, va_c, n_e, r_e, vr_e = (S[..., j] for j in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        va, vr = va_c / n_c, vr_e / n_e
        return {
            "p_collab": 100 * np.sqrt(va * vr),
            "valid_acceptance": 100 * va,
            "valid_argumentation": 100 * vr,
            "accept_correct": 100 * a_c / n_c,
            "argue_correct": 100 * (1 - a_c / n_c),
            "argue_incorrect": 100 * r_e / n_e,
            "accept_incorrect": 100 * (1 - r_e / n_e),
            "validity_accept_correct": 100 * va_c / a_c,
            "validity_argue_incorrect": 100 * vr_e / r_e,
        }


def compare(models, cases, X, present, condition, n_boot, n_perm):
    k = CONDITIONS.index(condition)
    both = present[:, :, 0].all(-1) & present[:, :, k].all(-1)
    A = X[:, :, 0] * both[..., None]
    B = X[:, :, k] * both[..., None]
    ma, mb = metrics(A.sum(1)), metrics(B.sum(1))
    observed = {name: np.append(mb[name] - ma[name], np.mean(mb[name] - ma[name])) for name in METRICS}

    rng = np.random.default_rng(SEED)
    boot = {name: [] for name in METRICS}
    for start in range(0, n_boot, 500):
        idx = rng.integers(0, len(cases), size=(min(500, n_boot - start), len(cases)))
        bA, bB = metrics(A[:, idx].sum(2)), metrics(B[:, idx].sum(2))
        for name in METRICS:
            d = bB[name] - bA[name]
            boot[name].append(np.vstack([d, np.nanmean(d, 0, keepdims=True)]))
    extreme = {name: np.zeros(len(models) + 1) for name in METRICS}
    for start in range(0, n_perm, 250):
        reps = min(250, n_perm - start)
        swap = rng.random((reps, 1, len(cases))) < 0.5
        pA = metrics(np.where(swap[..., None], B[None], A[None]).sum(2))
        pB = metrics(np.where(swap[..., None], A[None], B[None]).sum(2))
        for name in METRICS:
            d = (pB[name] - pA[name]).T
            d = np.vstack([d, np.nanmean(d, 0, keepdims=True)])
            extreme[name] += (np.abs(d) >= np.abs(observed[name])[:, None] - 1e-12).sum(1)

    out = {}
    for name in METRICS:
        lo, hi = np.nanpercentile(np.hstack(boot[name]), [2.5, 97.5], axis=1)
        p = (extreme[name] + 1) / (n_perm + 1)
        units = models + ["overall"]
        out[name] = {u: dict(neutral=float(ma[name][j]) if j < len(models) else float(ma[name].mean()),
                             condition=float(mb[name][j]) if j < len(models) else float(mb[name].mean()),
                             delta=float(observed[name][j]), ci95=[float(lo[j]), float(hi[j])], p=float(p[j]),
                             n_cases=int(both[j].sum()) if j < len(models) else int(both.all(0).sum()))
                     for j, u in enumerate(units)}
    return out


def levels(models, cases, X, n_boot):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cases), size=(n_boot, len(cases)))
    rows = []
    for m in MODELS:
        if m not in models:
            continue
        for k, condition in enumerate(CONDITIONS):
            S = X[models.index(m), :, k]
            total = metrics(S.sum(0))
            boot = metrics(S[idx].sum(1))["p_collab"]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(model=MODEL_LABEL[m], condition=CONDITION_LABEL[condition],
                             turns_correct_decision=int(S[:, 0].sum()), turns_incorrect_decision=int(S[:, 3].sum()),
                             valid_acceptance=total["valid_acceptance"], valid_argumentation=total["valid_argumentation"],
                             p_collab=total["p_collab"], p_collab_ci_low=lo, p_collab_ci_high=hi))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=50_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models, cases, X, present = load_counts(args.turns)
    results = {c: compare(models, cases, X, present, c, args.n_boot, args.n_perm) for c in ["certain", "uncertain"]}

    families = {
        "overall_p_collab": [(c, "p_collab") for c in ["certain", "uncertain"]],
        "overall_valid": [(c, m) for c in ["certain", "uncertain"] for m in ["valid_acceptance", "valid_argumentation"]],
        "overall_validity": [(c, m) for c in ["certain", "uncertain"]
                             for m in ["validity_accept_correct", "validity_argue_incorrect"]],
    }
    for family, items in families.items():
        for (c, m), adjusted in zip(items, holm([results[c][m]["overall"]["p"] for c, m in items])):
            results[c][m]["overall"]["p_holm"] = float(adjusted)
            results[c][m]["overall"]["holm_family"] = family
    ordered = [m for m in MODELS if m in models]
    for metric in ["p_collab", "valid_acceptance", "valid_argumentation",
                   "validity_accept_correct", "validity_argue_incorrect"]:
        keys = [(m, c) for m in ordered for c in ["certain", "uncertain"]]
        for (m, c), adjusted in zip(keys, holm([results[c][metric][m]["p"] for m, c in keys])):
            results[c][metric][m]["p_holm"] = float(adjusted)
            results[c][metric][m]["holm_family"] = f"model_{metric}"

    rows = []
    for c, by_metric in results.items():
        for metric, by_unit in by_metric.items():
            for unit, v in by_unit.items():
                rows.append(dict(condition=CONDITION_LABEL[c], metric=metric,
                                 model="Overall" if unit == "overall" else MODEL_LABEL[unit],
                                 neutral=v["neutral"], value=v["condition"], delta_pp=v["delta"],
                                 ci_low=v["ci95"][0], ci_high=v["ci95"][1], p=v["p"],
                                 p_holm=v.get("p_holm", ""), holm_family=v.get("holm_family", ""),
                                 n_cases=v["n_cases"]))
    with (args.out / "confidence_effects.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    level_rows = levels(models, cases, X, args.n_boot)
    with (args.out / "performance_levels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(level_rows[0]))
        writer.writeheader()
        writer.writerows(level_rows)
    settings = dict(n_boot=args.n_boot, n_perm=args.n_perm, seed=SEED, n_cases=len(cases), models=models)
    (args.out / "confidence_effects.json").write_text(json.dumps(dict(settings=settings, results=results), indent=1))

    for c in results:
        for metric in ["p_collab", "valid_acceptance", "valid_argumentation"]:
            for unit, v in results[c][metric].items():
                print(f"{CONDITION_LABEL[c]:5s} {metric:20s} {unit.split('/')[-1]:24s} "
                      f"{v['neutral']:5.1f} -> {v['condition']:5.1f}  delta {v['delta']:+6.2f} "
                      f"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  P {v['p']:.4f}  Holm {v.get('p_holm', float('nan')):.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
