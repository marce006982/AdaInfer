from collections import deque
import itertools
import sys
import threading
import time

from core import *

sys.path.insert(0, str(PILOT))
from measure import infer


def run_online(path, trace, cases, policy, profile):
    ready = deque()
    condition = threading.Condition()
    epoch = time.monotonic() + .20
    timing = time.monotonic

    def submit():
        for planned in trace:
            target = epoch + planned["offset_s"]
            while (remaining := target - timing()) > 0:
                time.sleep(remaining)
            with condition:
                arrival = timing()
                ready.append(dict(planned, arrived=arrival, due=arrival + planned["deadline_s"]))
                condition.notify()

    child = threading.Thread(target=submit, daemon=True)
    child.start()
    temporary = path.with_suffix(".incomplete")
    with temporary.open("w") as file:
        for index in range(len(trace)):
            with condition:
                available = condition.wait_for(lambda: bool(ready), timeout=90)
                if not available:
                    raise TimeoutError(f"arrival worker did not emit request {index}")
                clock = timing()
                visible = list(itertools.islice(ready, WINDOW))
                queue_depth = len(ready)
                request = ready.popleft()
            case = cases[request["id"]]
            assert classify(case) == request["mode"]
            model, score = select(policy, visible, clock, profile)
            dispatch = timing()
            result = infer(model, 128, case["prompt"])
            completed = timing()
            parsed = action(result["output"], case["choices"])
            correct = parsed in case["accepted"]
            timely = completed <= request["due"]
            row = dict(
                index=index, id=request["id"], mode=request["mode"], model=model, cap=128,
                correct=correct, timely=timely, joint=correct and timely,
                parsed=parsed, raw=result["output"], finish_reason=result["finish_reason"],
                queue_depth=queue_depth, visible=[x["id"] for x in visible[1:]], scores=score,
                arrived_s=request["arrived"] - epoch, completed_s=completed - epoch,
                emission_jitter_s=request["arrived"] - epoch - request["offset_s"],
                deadline_s=request["deadline_s"], planned_s=request["offset_s"],
                local_slack_model=local_policy(request, clock, profile),
                expired_at_dispatch=clock >= request["due"],
                # HTTP wall time excludes routing. Dispatch/response use one host clock.
                controller_s=dispatch-clock, server_latency_s=result["latency_s"],
                service_s=completed-dispatch, queue_s=dispatch-request["arrived"],
                response_s=completed-request["arrived"], tokens=result["tokens"],
                prompt_tokens=result["prompt_tokens"],
            )
            file.write(json.dumps(row)+"\n")
            file.flush()
            assert trace[index]["id"] == request["id"]
    child.join(timeout=5)
    assert not child.is_alive()
    temporary.replace(path)


def plan_blocks():
    schedule = []
    for index, seed in enumerate(SEEDS):
        first, second = PATTERNS if index % 2 == 0 else PATTERNS[::-1]
        for pattern in (first, second):
            shift = (index + PATTERNS.index(pattern)) % len(POLICIES)
            order = POLICIES[shift:] + POLICIES[:shift]
            if index % 2:
                order = order[::-1]
            schedule.extend((seed, pattern, policy) for policy in order)
    return schedule


def main():
    raw = (HERE / "cases.json").read_bytes()
    manifest = load(HERE / "holdout_manifest.json")
    assert hashlib.sha256(raw).hexdigest() == manifest["cases_sha256"]
    cases = {c["id"]: c for c in json.loads(raw)}
    assert len(cases) == manifest["cases"]
    test_traces(cases, SEEDS)
    samples = {
        tuple(key.split("/")): values["samples"]
        for key,values in load(HERE / "development_profiles.json").items()
    }
    profile = profiles(samples)
    plans = plan_blocks()
    experiment = {
        "cases_sha256": manifest["cases_sha256"],
        "profile_sha256": hashlib.sha256((HERE/"development_profiles.json").read_bytes()).hexdigest(),
        "controller_sha256": hashlib.sha256((HERE/"core.py").read_bytes()).hexdigest(),
        "blocks": [{"seed":s,"pattern":p,"policy":m} for s,p,m in plans],
        "seeds": list(SEEDS), "gap_s": 1.37,
        "deadlines_s": DEADLINES, "token_cap":128, "lookahead":WINDOW,
        "traces": {f"{s}_{p}": make_trace(cases,p,s,1.37) for s in SEEDS for p in PATTERNS},
    }
    plan_path = HERE / "live_plan.json"
    if plan_path.is_file():
        assert load(plan_path) == experiment
    else:
        save(plan_path,experiment)
    root = HERE / "live"
    root.mkdir(exist_ok=True)
    for number,(seed, pattern, policy) in enumerate(plans,1):
        path = root / f"{seed}_{pattern}_{policy}.jsonl"
        trace = experiment["traces"][f"{seed}_{pattern}"]
        if path.exists():
            rows = list(map(json.loads,path.read_text().splitlines()))
            assert [r["id"] for r in rows] == [x["id"] for x in trace]
            print("RESUME",number,seed,pattern,policy,flush=True)
            continue
        for m in MODELS:
            infer(m, 16, "Choose 1. End with FINAL: 1.")
        print("START",number,seed,pattern,policy,time.strftime("%T"),flush=True)
        run_online(path,trace,cases,policy,profile)
        rows = list(map(json.loads,path.read_text().splitlines()))
        print("DONE",number,seed,pattern,policy,metrics(rows),flush=True)
    (HERE/"online.done").write_text(f"{len(plans)} completed runs; {len(cases)*len(plans)} scored requests\n")


if __name__=="__main__":
    main()

