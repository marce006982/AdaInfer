"""Shared trace, policy, parser, and measurement definitions."""
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "alfworld_budget_pilot_20261201"
MODELS = ("0.6B", "4B")
MODES = ("normal", "recovery")
POLICIES = ("fixed", "slack", "adaptive")
SEEDS = (2026120101, 2026120102, 2026120103, 2026120104)
DEADLINES = {"normal": 1.5, "recovery": 4.0}
GAPS = (2.11, 1.37, 1.06)
PATTERNS = ("interleaved", "burst")
WINDOW = 4
FINAL = re.compile(r"(?im)^\s*FINAL:\s*(\d+)\s*\.?\s*$")
NUMBER = re.compile(r"^\s*(\d+)\s*\.?\s*$")
WITH_ACTION = re.compile(r"(?im)^\s*FINAL:\s*([1-6])\.\s*([^\r\n]+?)\s*$")


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def classify(case):
    return "recovery" if case["last_result"].strip() == "Nothing happens." else "normal"


def action(output, options):
    lines = FINAL.findall(output)
    simple = NUMBER.fullmatch(output)
    if lines or simple:
        answer = int(lines[-1]) if lines else int(simple[1])
        return answer if 1 <= answer <= len(options) else None
    annotated = list(WITH_ACTION.finditer(output))
    if not annotated:
        return None
    answer = int(annotated[-1][1])
    return answer if options[answer - 1] == annotated[-1][2].strip() else None


def percentile(values, threshold):
    return sorted(values)[math.ceil(threshold * len(values)) - 1]


def pilot():
    cases = {c["id"]: c for c in load(PILOT / "cases.json")}
    assert len(cases) == 48
    outcomes = {}
    samples = {(mode, model): [] for mode in MODES for model in MODELS}
    for line in (PILOT / "requests.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["cap"] != 128:
            continue
        case = cases[row["id"]]
        assert classify(case) == case["mode"] == row["mode"]
        correct = action(row["output"], case["choices"]) in case["accepted"]
        outcome = (row["latency_s"], bool(correct))
        outcomes[case["id"], row["model"]] = outcome
        samples[row["mode"], row["model"]].append(outcome)
    assert len(outcomes) == 96 and all(len(rows) == 24 for rows in samples.values())
    return cases, outcomes, samples


@dataclass(frozen=True)
class Profile:
    samples: tuple
    mean: float
    p90: float
    correct_durations: tuple

    def prob(self, slack):
        return bisect_right(self.correct_durations, slack) / len(self.samples)


def profiles(samples):
    return {
        key: Profile(tuple(rows), statistics.mean(x[0] for x in rows),
                     percentile([x[0] for x in rows], .90),
                     tuple(sorted(d for d, correct in rows if correct)))
        for key, rows in samples.items()
    }


def type_order(pattern, n, seed):
    if pattern == "interleaved":
        base = ("normal", "recovery")
    elif pattern == "burst":
        base = ("recovery", "recovery", "recovery", "normal", "recovery", "recovery",
                "normal", "normal", "normal", "recovery", "normal", "normal")
    else:
        raise ValueError(pattern)
    if seed % 2:
        base = base[len(base) // 2:] + base[:len(base) // 2]
    remaining = {"normal": n, "recovery": n}
    result = []
    while len(result) < 2 * n:
        for mode in base:
            if remaining[mode] > 0:
                result.append(mode)
                remaining[mode] -= 1
    assert not any(remaining.values())
    return result


def make_trace(cases, pattern, seed, mean_gap, uniform=False):
    rng = random.Random(seed)
    pools = {mode: sorted(c["id"] for c in cases.values() if c["mode"] == mode) for mode in MODES}
    assert len(pools["normal"]) == len(pools["recovery"])
    n = len(pools["normal"])
    for key in MODES:
        rng.shuffle(pools[key])
    intervals = [rng.uniform(.85, 1.15) for _ in range(2 * n - 1)]
    scale = mean_gap / statistics.mean(intervals)
    offsets = [0.0]
    for value in intervals:
        offsets.append(offsets[-1] + value * scale)
    return [
        {"id": pools[mode].pop(), "mode": mode, "offset_s": offset,
         "deadline_s": 3.0 if uniform else DEADLINES[mode]}
        for offset, mode in zip(offsets, type_order(pattern, n, seed), strict=True)
    ]


def local_policy(request, now, profile):
    if request["mode"] == "normal":
        return "0.6B"
    return "4B" if request["due"] - now >= profile["recovery", "4B"].p90 else "0.6B"


def joint_score(ready, now, profile, model):
    head = ready[0]
    head_profile = profile[head["mode"], model]
    slack = head["due"] - now
    score = 0.0
    for service, correct in head_profile.samples:
        clock = now + service
        gain = int(correct and service <= slack)
        for later in ready[1:WINDOW]:
            submodel = local_policy(later, clock, profile)
            later_profile = profile[later["mode"], submodel]
            gain += later_profile.prob(later["due"] - clock)
            clock += later_profile.mean
        score += gain
    return score / len(head_profile.samples)


def select(policy, ready, now, profile):
    head = ready[0]
    if head["mode"] == "normal" or head["due"] <= now:
        return "0.6B", {}
    if policy == "fixed":
        return "4B", {}
    local = local_policy(head, now, profile)
    if policy == "slack" or len(ready) == 1:
        return local, {}
    assert policy == "adaptive"
    values = {model: joint_score(ready, now, profile, model) for model in MODELS}
    alternate = "4B" if local == "0.6B" else "0.6B"
    return (alternate if values[alternate] > values[local] + 1e-9 else local), values


def metrics(events):
    n = len(events)
    return {
        "n": n, "correct": sum(r["correct"] for r in events),
        "joint": sum(r["joint"] for r in events),
        "timely": sum(r["timely"] for r in events),
        "large": sum(r["model"] == "4B" for r in events),
        "service_sum_s": sum(r["service_s"] for r in events),
        "queue_mean_s": statistics.mean(r["queue_s"] for r in events),
        "response_mean_s": statistics.mean(r["response_s"] for r in events),
        "response_p95_s": percentile([r["response_s"] for r in events], .95),
    }


def test_traces(cases, seeds):
    expected = set(cases)
    for seed in seeds:
        inter = make_trace(cases, "interleaved", seed, 1.37)
        burst = make_trace(cases, "burst", seed, 1.37)
        assert [r["offset_s"] for r in inter] == [r["offset_s"] for r in burst]
        assert {r["id"] for r in inter} == {r["id"] for r in burst} == expected
        assert all(x["mode"] != y["mode"] for x, y in zip(inter, inter[1:]))
        assert any(burst[i]["mode"] == burst[i+1]["mode"] == burst[i+2]["mode"] == "recovery"
                   for i in range(len(burst)-2))
        for trace in (inter, burst):
            assert abs(trace[-1]["offset_s"] / (len(trace)-1) - 1.37) < 1e-10
            assert all(r["mode"] == classify(cases[r["id"]]) for r in trace)

