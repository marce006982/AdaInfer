"""Run four FIFO policies on the disjoint 24-group ALFWorld cohort."""
from bisect import bisect_right
from collections import deque
from itertools import islice
from pathlib import Path
from statistics import median
import hashlib
import json
import sys
import threading
import time

WORK = Path(__file__).resolve().parent
BASE = WORK.parent
sys.path.insert(0, str(BASE))

import audit
import core
from online import infer

POLICIES = ("all_small", "fixed", "slack", "reserve")
GAPS = (1.37, 2.11)
SEEDS = (2026120123, 2026120124)
CAP = 128
SMALL, LARGE = core.MODELS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(policy, head, waiting, now, arrivals, profile):
    if policy == "all_small":
        return SMALL, None
    underlying = "slack" if policy == "reserve" else policy
    model, _ = core.select(underlying, [head], now, profile)
    if policy != "reserve" or model == SMALL:
        return model, None
    if len(arrivals) < 2:
        return SMALL, None

    normal = next((item for item in waiting if item["mode"] == "normal"), None)
    if normal is not None:
        slack = normal["due"] - now
    else:
        elapsed = now - arrivals[-1]
        residuals = [b - a - elapsed for a, b in zip(arrivals, arrivals[1:]) if b - a >= elapsed]
        until_arrival = median(residuals) if residuals else 0.0
        slack = until_arrival + core.DEADLINES["normal"]
    budget = slack - profile["normal", SMALL].p90
    return (LARGE if profile["recovery", LARGE].p90 <= budget else SMALL), budget


def run_online(path, trace, cases, policy, profile):
    pending = deque()
    arrivals = []
    condition = threading.Condition()
    epoch = time.monotonic() + .20

    def clock():
        return time.monotonic() - epoch

    def submit():
        for planned in trace:
            while (delay := planned["offset_s"] - clock()) > 0:
                time.sleep(delay)
            with condition:
                arrived = clock()
                arrivals.append(arrived)
                pending.append(dict(planned, arrived=arrived, due=arrived + planned["deadline_s"]))
                condition.notify()

    child = threading.Thread(target=submit, daemon=True)
    child.start()
    temporary = path.with_suffix(".incomplete")
    with temporary.open("w") as file:
        for index in range(len(trace)):
            with condition:
                if not condition.wait_for(lambda: bool(pending), timeout=90):
                    raise TimeoutError(f"arrival worker stopped before request {index}")
                decision = clock()
                head = pending.popleft()
                waiting = tuple(pending)
                history = tuple(arrivals)
            case = cases[head["id"]]
            assert trace[index]["id"] == case["id"] and core.classify(case) == head["mode"]
            model, budget = select(policy, head, waiting, decision, history, profile)
            dispatch = clock()
            answer = infer(model, CAP, case["prompt"])
            completed = clock()
            parsed = core.action(answer["output"], case["choices"])
            correct = parsed in case["accepted"]
            timely = completed <= head["due"]
            row = dict(
                index=index, id=case["id"], mode=head["mode"], model=model, cap=CAP,
                correct=correct, timely=timely, joint=correct and timely, parsed=parsed,
                raw=answer["output"], finish_reason=answer["finish_reason"],
                queue_depth=len(waiting)+1, visible=[r["id"] for r in islice(waiting, core.WINDOW-1)],
                scores={}, decision_s=decision, reserve_budget_s=budget, seen_arrivals=len(history),
                arrived_s=head["arrived"], completed_s=completed,
                emission_jitter_s=head["arrived"]-head["offset_s"], deadline_s=head["deadline_s"],
                planned_s=head["offset_s"], local_slack_model=core.local_policy(head, decision, profile),
                expired_at_dispatch=decision >= head["due"], controller_s=dispatch-decision,
                server_latency_s=answer["latency_s"], service_s=completed-dispatch,
                queue_s=dispatch-head["arrived"], response_s=completed-head["arrived"],
                tokens=answer["tokens"], prompt_tokens=answer["prompt_tokens"])
            file.write(json.dumps(row) + "\n")
            file.flush()
    child.join(timeout=5)
    assert not child.is_alive()
    temporary.replace(path)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(rows, trace, cases, policy, profile):
    audit.verify_one(rows, trace, cases, policy)
    arrivals = [row["arrived_s"] for row in rows]
    assert all(a <= b for a, b in zip(arrivals, arrivals[1:]))
    for i, row in enumerate(rows):
        decision = row["decision_s"]
        count = bisect_right(arrivals, decision)
        assert count == row["seen_arrivals"] == i + row["queue_depth"]
        assert abs(decision+row["controller_s"]-row["arrived_s"]-row["queue_s"]) < 1e-8
        visible = [dict(r, due=r["arrived_s"]+r["deadline_s"]) for r in rows[i:count]]
        model, budget = select(policy, visible[0], visible[1:], decision, arrivals[:count], profile)
        assert model == row["model"], (row["id"], policy, model, row["model"])
        assert budget == row["reserve_budget_s"]
        assert row["prompt_tokens"]+CAP <= 4096


def summarize(plan, cases, profile):
    pools = {}
    report = {"task_groups":len(cases)//2, "states":len(cases), "experimental_plan":plan,
              "full":{}, "per_seed":{}, "paired_differences":{}, "decision_audit":{}}
    for block in plan["schedule"]:
        gap, seed, policy = block["gap_s"], block["seed"], block["policy"]
        path = WORK / "independent_live" / f"{gap:.2f}_{seed}_{policy}.jsonl"
        if not path.exists():
            continue
        rows = read_rows(path)
        verify(rows, plan["traces"][f"{gap:.2f}_{seed}"], cases, policy, profile)
        pools[gap,seed,policy] = rows
        report["per_seed"].setdefault(str(gap),{}).setdefault(seed,{})[policy] = core.metrics(rows)
    for gap in GAPS:
        by_policy = {}
        for policy in POLICIES:
            rows = [r for seed in SEEDS for r in pools.get((gap,seed,policy),())]
            if not rows:
                continue
            metrics = core.metrics(rows)
            metrics["by_mode"] = {mode:core.metrics([r for r in rows if r["mode"]==mode])
                                  for mode in core.MODES}
            if policy == "reserve":
                metrics["rejected_local_upgrades"] = sum(
                    r["model"]==SMALL and r["local_slack_model"]==LARGE for r in rows)
                metrics["warm_start_rejections"] = sum(
                    r["model"]==SMALL and r["local_slack_model"]==LARGE and r["seen_arrivals"]<2 for r in rows)
            by_policy[policy] = metrics
        report["full"][str(gap)] = by_policy
        paired = {}
        decisions = {}
        for seed in SEEDS:
            if not all((gap,seed,p) in pools for p in POLICIES):
                continue
            rows = {p:pools[gap,seed,p] for p in POLICIES}
            paired[seed] = {
                p:{metric:core.metrics(rows["reserve"])[metric]-core.metrics(rows[p])[metric]
                   for metric in ("joint","correct","timely","large")}
                for p in POLICIES[:-1]}
            decisions[seed] = [
                {"id":new["id"], "mode":new["mode"],
                 "reserve_model":new["model"],"slack_model":old["model"],
                 "reserve_joint":new["joint"],"slack_joint":old["joint"]}
                for new, old in zip(rows["reserve"],rows["slack"],strict=True)
                if (new["model"],new["joint"])!=(old["model"],old["joint"])]
        report["paired_differences"][str(gap)] = paired
        report["decision_audit"][str(gap)] = decisions
    report["completed_runs"] = len(pools)
    report["audited_requests"] = sum(map(len,pools.values()))
    core.save(WORK/"independent_online_summary.json", report)
    return report


def main():
    manifest = core.load(WORK/"independent_manifest.json")
    cases_path = WORK/"independent_cases.json"
    assert sha(cases_path) == manifest["cases_sha256"]
    cases = {r["id"]:r for r in core.load(cases_path)}
    assert len(cases)==48 and all(r["split"]=="valid_seen" for r in cases.values())
    old = [r for path in (BASE/"cases.json",core.PILOT/"cases.json") for r in core.load(path)]
    assert not {r["source_sha256"] for r in old} & {r["source_sha256"] for r in cases.values()}
    assert not {r["source"].split("/")[0] for r in old} & {r["group"] for r in cases.values()}

    old_plan = core.load(BASE/"live_plan.json")
    profile_path = BASE/"development_profiles.json"
    assert sha(profile_path)==old_plan["profile_sha256"] and sha(BASE/"core.py")==old_plan["controller_sha256"]
    profile = core.profiles({tuple(k.split("/")):v["samples"] for k,v in core.load(profile_path).items()})
    assert old_plan["deadlines_s"]==core.DEADLINES and old_plan["token_cap"]==CAP
    assert select("reserve",{"mode":"recovery","due":4.},[],0.,[0.],profile)[0]==SMALL
    assert select("reserve",{"mode":"recovery","due":5.},[],1.,[0.,1.],profile)[0]==SMALL
    assert select("reserve",{"mode":"recovery","due":6.},[],2.,[-.4,2.],profile)[0]==LARGE
    assert select("reserve",{"mode":"recovery","due":6.},[{"mode":"normal","due":2.7}],2.,[-.4,2.],profile)[0]==SMALL

    traces = {}
    for gap in GAPS:
        for seed in SEEDS:
            trace = core.make_trace(cases,"burst",seed,gap)
            assert len(trace)==len(cases) and {r["id"] for r in trace}==set(cases)
            assert abs(trace[-1]["offset_s"]/(len(cases)-1)-gap)<1e-10
            traces[f"{gap:.2f}_{seed}"] = trace
    orders = (
        (GAPS[1],SEEDS[0],("all_small","fixed","slack","reserve")),
        (GAPS[0],SEEDS[0],("slack","reserve","all_small","fixed")),
        (GAPS[0],SEEDS[1],("fixed","all_small","reserve","slack")),
        (GAPS[1],SEEDS[1],("reserve","slack","fixed","all_small")),
    )
    schedule = [dict(gap_s=gap,seed=seed,policy=policy) for gap,seed,order in orders for policy in order]
    plan = dict(cases_sha256=manifest["cases_sha256"], source_split="valid_seen",
                runner_sha256=sha(Path(__file__)), calibration_sha256=sha(profile_path),
                calibration_from="Original 24 disjoint development groups", protocol_sha256=sha(WORK/"LIVE_PROTOCOL.md"),
                core_sha256=sha(BASE/"core.py"), request_function_sha256=sha(core.PILOT/"measure.py"),
                pattern="burst", deadlines_s=core.DEADLINES, token_cap=CAP, schedule=schedule)
    plan_with_traces = dict(plan,traces=traces)
    frozen = WORK/"independent_live_plan.json"
    if frozen.exists():
        assert core.load(frozen)==plan_with_traces
    else:
        core.save(frozen,plan_with_traces)
    if "--preflight" in sys.argv:
        print("PREFLIGHT", len(schedule), "runs", len(cases), "requests per run", flush=True)
        return
    out = WORK/"independent_live"
    out.mkdir(exist_ok=True)
    for i, block in enumerate(schedule,1):
        gap,seed,policy = block["gap_s"],block["seed"],block["policy"]
        trace = traces[f"{gap:.2f}_{seed}"]
        path = out/f"{gap:.2f}_{seed}_{policy}.jsonl"
        if not path.exists():
            for model in core.MODELS:
                infer(model,16,"Choose 1. End with FINAL: 1.")
            print("START",i,gap,seed,policy,time.strftime("%T"),flush=True)
            run_online(path,trace,cases,policy,profile)
        rows = read_rows(path)
        verify(rows,trace,cases,policy,profile)
        print("DONE",i,gap,seed,policy,json.dumps(core.metrics(rows)),flush=True)
        if i%len(POLICIES)==0:
            summarize(plan_with_traces,cases,profile)
    final = summarize(plan_with_traces,cases,profile)
    assert final["completed_runs"]==16 and final["audited_requests"]==768
    print("AUDITED",final["completed_runs"],final["audited_requests"],flush=True)


if __name__=="__main__":
    main()
