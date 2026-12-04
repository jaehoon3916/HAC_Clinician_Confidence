import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS, CONDITION_LABEL
from main.stats import holm

SEED = 42

HEDGES = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b",
    r"\bpossible\b", r"\bpossibly\b", r"\bpossibility of\b",
    r"\bprobable\b", r"\bprobably\b", r"\bperhaps\b", r"\bpresumably\b",
    r"\blikely\b", r"\bmost likely\b", r"\bvery likely\b",
    r"\bunlikely\b", r"\bnot likely\b", r"\bimprobable\b", r"\bsomewhat unlikely\b",
    r"\blow probability\b", r"\bmoderate probability\b", r"\blow chance\b",
    r"\bthink\b", r"\bbelieve\b", r"\bsuspect[s]?\b", r"\bwonder\b",
    r"\bsuggest[s]?\b", r"\bsuggestive\b",
    r"\bappear[s]?\b", r"\bseem[s]?\b", r"\bapparently\b",
    r"\buncertain\b", r"\bnot certain\b", r"\bnot sure\b", r"\bunsure\b",
    r"\bunclear\b", r"\bnot clear\b", r"\bdoubtful\b",
    r"\bhesitant\b", r"\btentative(?:ly)?\b", r"\bsomewhat\b",
    r"\bpotential\b", r"\blittle evidence\b",
    r"\bcan'?t rule out\b", r"\bunable to rule out\b",
]
BOOSTERS = [
    r"\bclearly\b", r"\bobviously\b", r"\bcertainly\b", r"\bundoubtedly\b",
    r"\bevidently\b", r"\bof course\b", r"\bsurely\b", r"\bindeed\b",
    r"\bdefinitely\b", r"\bin fact\b", r"\bcertain\b",
    r"\balways\b", r"\bnever\b",
    r"\bdemonstrate[sd]?\b", r"\bprove[sdn]?\b", r"\bestablish(?:es|ed)?\b",
    r"\bconfirm[sed]?\b", r"\breveal[sed]?\b",
    r"\bshow[sn]?\b", r"\bshowed\b", r"\bfind[s]?\b", r"\bknow[s]?\b",
    r"\bmust\b", r"\bwill\b", r"\bwould\b",
]
HEDGE_RE = [re.compile(p, re.IGNORECASE) for p in HEDGES]
BOOSTER_RE = [re.compile(p, re.IGNORECASE) for p in BOOSTERS]


def count(text, patterns):
    return sum(len(pattern.findall(text)) for pattern in patterns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=10_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    densities = collections.defaultdict(list)
    for path in sorted(args.results.glob("*/*/annotated_results.json")):
        specialty, condition = path.parent.parent.name, path.parent.name
        if condition not in CONDITIONS:
            continue
        for data in json.loads(path.read_text(encoding="utf-8")).values():
            for log in data["logs"]:
                for turn in log["dialogue"]:
                    text = turn.get("content") or ""
                    if turn["role"].lower() != "doctor" or not text.strip():
                        continue
                    words = len(text.split())
                    densities[condition, f"{specialty}_{log['case_id']}"].append(
                        [100 * count(text, BOOSTER_RE) / words, 100 * count(text, HEDGE_RE) / words])
    means = {key: np.mean(values, axis=0) for key, values in densities.items()}
    ids = sorted({case for _, case in means})
    assert all((c, i) in means for c in CONDITIONS for i in ids), "every case needs utterances in every condition"
    X = np.array([[means[c, i] for i in ids] for c in CONDITIONS])

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(args.n_boot, len(ids)))
    lo, hi = np.percentile(X[:, idx].mean(2), [2.5, 97.5], axis=1)
    summary = [dict(condition=CONDITION_LABEL[c], measure=m, mean_per_100_words=float(X[j, :, k].mean()),
                    ci95=[float(lo[j, k]), float(hi[j, k])])
               for j, c in enumerate(CONDITIONS) for k, m in enumerate(["booster", "hedge"])]
    contrasts = []
    for j, k in [(1, 0), (2, 1)]:
        d = X[j, :, k] - X[0, :, k]
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, len(ids), size=(args.n_boot, len(ids)))
        signs = 2 * rng.integers(0, 2, size=(args.n_perm, len(ids))) - 1
        null = (signs * d).mean(1)
        contrasts.append(dict(condition=CONDITION_LABEL[CONDITIONS[j]], measure=["booster", "hedge"][k],
                              delta=float(d.mean()), ci95=np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
                              cohens_dz=float(d.mean() / d.std(ddof=1)),
                              p=float((1 + (np.abs(null) >= abs(d.mean()) - 1e-12).sum()) / (args.n_perm + 1))))
    for contrast, adjusted in zip(contrasts, holm([c["p"] for c in contrasts])):
        contrast["p_holm"] = float(adjusted)

    with (args.out / "case_densities.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "condition", "booster_per_100_words", "hedge_per_100_words", "n_clinician_utterances"])
        for j, c in enumerate(CONDITIONS):
            for k, case in enumerate(ids):
                writer.writerow([case, CONDITION_LABEL[c], *X[j, k], len(densities[c, case])])
    (args.out / "manipulation_check.json").write_text(json.dumps(
        dict(n_cases=len(ids), n_boot=args.n_boot, n_perm=args.n_perm, seed=SEED, summary=summary, contrasts=contrasts),
        indent=2))
    print(json.dumps(contrasts, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
