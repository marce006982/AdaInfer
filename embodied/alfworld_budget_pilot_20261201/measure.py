#!/usr/bin/env python3
"""Measure four model/budget settings on each frozen ALFWorld state."""
import hashlib
import json
import random
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

WORK = Path(__file__).resolve().parent
PORTS = {"0.6B": 18161, "4B": 18162}
ACTIONS = [(model, cap) for model in PORTS for cap in (128, 256)]
FINAL = re.compile(r"(?im)^\s*FINAL:\s*(\d+)\s*\.?\s*$")
ONLY_NUMBER = re.compile(r"^\s*(\d+)\s*\.?\s*$")
OUTPUT = WORK / "requests.jsonl"


def infer(model, cap, prompt):
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": "You are an embodied agent. Choose exactly one next action from the list."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": cap,
        "temperature": 0,
        "seed": 20261201,
        "cache_prompt": False,
        "stream": False,
    }
    request = Request(f"http://127.0.0.1:{PORTS[model]}/v1/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    tick = time.perf_counter()
    with urlopen(request, timeout=150) as response:
        result = json.load(response)
    latency = time.perf_counter() - tick
    c = result["choices"][0]
    message = c["message"]
    content = message.get("content") or ""
    matches = FINAL.findall(content)
    fallback = ONLY_NUMBER.fullmatch(content)
    choice = int(matches[-1]) if matches else int(fallback.group(1)) if fallback else None
    return dict(
        output=content,
        reasoning=message.get("reasoning_content") or message.get("reasoning") or "",
        choice=choice,
        finish_reason=c.get("finish_reason"),
        prompt_tokens=result["usage"]["prompt_tokens"],
        tokens=result["usage"]["completion_tokens"],
        latency_s=latency,
    )


def main():
    serialized = (WORK / "cases.json").read_bytes()
    manifest = json.loads((WORK / "freeze_manifest.json").read_text())
    assert hashlib.sha256(serialized).hexdigest() == manifest["cases_sha256"]
    cases = json.loads(serialized)
    assert len(cases) == 48 and len({r["id"] for r in cases}) == 48
    rng = random.Random(20261201)
    rng.shuffle(cases)
    # All contenders see each state and are interleaved to balance thermal history.
    visited = set()
    if OUTPUT.exists():
        for line in OUTPUT.read_text().splitlines():
            row = json.loads(line)
            visited.add((row["id"], row["model"], row["cap"]))
    for model in PORTS:
        infer(model, 16, "Choose 1. End with FINAL: 1.")
    with OUTPUT.open("a", encoding="utf-8") as file:
        for i, case in enumerate(cases, 1):
            order = ACTIONS.copy()
            rng.shuffle(order)
            for model, cap in order:
                key = (case["id"], model, cap)
                if key in visited:
                    continue
                result = infer(model, cap, case["prompt"])
                success = int(result["choice"] in case["accepted"])
                row = dict(id=case["id"], mode=case["mode"], model=model,
                           cap=cap, success=success, **result)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                visited.add(key)
            print("STATES", i, "REQUESTS", len(visited), flush=True)
    assert len(visited) == 192
    (WORK / "measure.done").write_text("192 complete\n")


if __name__ == "__main__":
    main()

