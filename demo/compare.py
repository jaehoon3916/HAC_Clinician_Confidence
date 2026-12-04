import csv
import json
import math
import sys


def load(path):
    if path.endswith(".json"):
        return json.load(open(path))
    return list(csv.DictReader(open(path)))


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    try:
        x, y = float(a), float(b)
        return (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
    except (TypeError, ValueError):
        return a == b


sys.exit(0 if same(load(sys.argv[1]), load(sys.argv[2])) else 1)
