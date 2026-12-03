"""Deployment-level quality admission for AdaInfer; no test labels used."""
import json
from pathlib import Path

def admit(rows, small="0.6B", large="4B"):
    """Compare empirical recovery correctness on independent calibration states."""
    by_model = {}
    for model in (small, large):
        sample = [r for r in rows if r["mode"] == "recovery" and r["model"] == model]
        if not sample:
            raise ValueError("Missing recovery calibration samples for " + model)
        by_model[model] = sum(bool(r["correct"]) for r in sample) / len(sample)
    return by_model[large] > by_model[small], by_model

if __name__ == "__main__":
    import sys
    with Path(sys.argv[1]).open(encoding="utf-8") as f:
        eligible, rates = admit([json.loads(line) for line in f if line.strip()])
    print(json.dumps({"admit_large_model": eligible, "recovery_correctness": rates}, indent=2))
