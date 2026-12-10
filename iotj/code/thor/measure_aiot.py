#!/usr/bin/env python3
"""E3.1 paired AIoT model evaluation and E3.2 real FIFO online execution."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from measure_phases import Capture, MODELS, Telemetry, append, get, marker, prior, stop
from prepare_aiot import DEADLINES, SYSTEM, score

WORKLOADS = {'W1': (60, 20, 10, 10), 'W2': (40, 20, 20, 20),
             'W3': (25, 15, 20, 40), 'W4': (40, 10, 10, 40)}
SEEDS = (2026120901, 2026120902, 2026120903)
POLICIES = ('all_small', 'all_large', 'fixed', 'slack', 'h4', 'opportunity', 'AdaInfer')
DATASET_SHA256 = '982f46e355e4cbaac3ae9226ecc270ea3c8e790b23e41445b077755559ab946c'


def home_stat(items):
    differences = Counter()
    for left, right in items:
        differences[left['home_id']] += int(right['correct']) - int(left['correct'])
    distribution = Counter({0: 1})
    for difference in differences.values():
        updated = Counter()
        for total, count in distribution.items():
            updated[total + difference] += count
            updated[total - difference] += count
        distribution = updated
    observed = sum(differences.values())
    probability = sum(count for total, count in distribution.items() if total >= observed) / sum(distribution.values())
    rr = random.Random(SEEDS[0])
    values = list(differences.values())
    scales = Counter(pair[0]['home_id'] for pair in items)
    assert len(set(scales.values())) == 1
    n = len(items)
    boot = sorted(sum(rr.choices(values, k=len(values))) / n for _ in range(4000))
    return probability, [boot[100], boot[3899]]


def wait_for_mark(path):
    for _ in range(12 * 60 * 4):
        if path.exists():
            return
        if path.with_name('campaign.failed').exists():
            raise RuntimeError(f'Prerequisite failed: {path.with_name("campaign.failed")}')
        time.sleep(5)
    raise TimeoutError(path)


def query(capture, model, case):
    no_thinking = '' if getattr(capture.args, 'active_pair', 'Qwen3') == 'Qwen2.5' else '<think>\n\n</think>\n\n'
    message = (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n'
               f'<|im_start|>user\n{case["prompt"]}<|im_end|>\n'
               f'<|im_start|>assistant\n{no_thinking}')
    prompt = capture.tokens(model, message, special=True)
    if len(prompt) + case['cap'] > 4608:
        raise ValueError(f'Case {case["id"]} exceeds context: {len(prompt)}')
    row = capture.infer(model, prompt, case['cap'])
    return dict(row, correct=score(row['output'], case))


def assess(capture, output, data):
    target = output / 'e3_1.jsonl'
    past = {(r['role'], r['id'], r['model']): r for r in prior(target)}
    for role in ('calibration', 'evaluation'):
        order = [(case, model) for case in data[role] for model in MODELS]
        random.Random(SEEDS[0]).shuffle(order)
        for case, model in order:
            key = (role, case['id'], model)
            if key in past:
                continue
            row = query(capture, model, case)
            row.update(role=role, id=case['id'], home_id=case['home_id'], kind=case['kind'])
            append(target, row)
            past[key] = row
            if len(past) % 24 == 0 or len(past) == 1:
                print('E3.1', len(past), flush=True)
    total = 2 * sum(len(data[role]) for role in ('calibration', 'evaluation'))
    if len(past) != total or len(prior(target)) != total:
        raise RuntimeError('E3.1 incomplete or duplicate rows')
    result = {}
    for role in ('calibration', 'evaluation'):
        result[role] = {}
        for kind in DEADLINES:
            items = [[past[role, c['id'], model] for model in MODELS]
                     for c in data[role] if c['kind'] == kind]
            wins = sum(not a['correct'] and b['correct'] for a, b in items)
            losses = sum(a['correct'] and not b['correct'] for a, b in items)
            n = wins + losses
            p = sum(math.comb(n, k) for k in range(wins, n+1)) / 2**n
            cluster_p, interval = home_stat(items)
            result[role][kind] = dict(n=len(items), wins=wins, losses=losses, one_sided_p=p,
                                      cluster_one_sided_p=cluster_p, paired_home_bootstrap_95=interval,
                                      model={model: dict(correct=sum(r[i]['correct'] for r in items),
                                                         median_s=statistics.median(r[i]['latency_ms'] / 1000 for r in items))
                                             for i, model in enumerate(MODELS)})
    gate = result['calibration']['recovery']
    admitted = gate['wins'] > gate['losses'] and gate['cluster_one_sided_p'] <= .05
    marker(output / 'e3_1.done', rows=total, accuracy=result, recovery_gate=admitted,
           gate_note='One-sided home-level paired sign-flip screen on calibration cases.')
    return past, admitted


def case_mix(cases, workload, seed, mean_gap):
    n = 128
    mix = list(zip(DEADLINES, WORKLOADS[workload]))
    counts = {k: n * share // 100 for k, share in mix}
    for k, _ in list(islice(sorted(mix, key=lambda x: -(n * x[1] % 100)), n - sum(counts.values()))):
        counts[k] += 1
    kinds = [kind for kind, count in counts.items() for _ in range(count)]
    rr = random.Random(seed)
    rr.shuffle(kinds)
    if workload == 'W4':
        rest = iter(kind for kind in kinds if kind != 'recovery')
        remaining = counts['recovery']
        chunks = (range(n // 4, n // 4 + remaining // 2), range(n // 2 + n // 8, n // 2 + n // 8 + remaining - remaining // 2))
        kinds = ['recovery' if any(i in c for c in chunks) else next(rest) for i in range(n)]
    assert Counter(kinds) == counts
    pools = {kind: [case for case in cases if case['kind'] == kind] for kind in DEADLINES}
    for pool in pools.values():
        rr.shuffle(pool)
    cursors = Counter()
    arrived = 0.0
    trace = []
    gaps = random.Random(seed ^ 101)
    for i, kind in enumerate(kinds):
        options = pools[kind]
        case = options[cursors[kind] % len(options)]
        cursors[kind] += 1
        trace.append(dict(index=i, id=case['id'], kind=kind,
                          mode='recovery' if kind == 'recovery' else 'normal', arrived=arrived,
                          due=arrived + DEADLINES[kind]))
        arrived += gaps.expovariate(1 / mean_gap)
    return trace


def run_series(capture, cases, trace, policy, profiles, admitted, original):
    events = []
    origin = time.perf_counter()
    cursor = 0
    for index, head in enumerate(trace):
        time.sleep(max(0.0, origin + head['arrived'] - time.perf_counter()))
        now = time.perf_counter() - origin
        while cursor < len(trace) and trace[cursor]['arrived'] <= now:
            cursor += 1
        waiting = trace[index+1:cursor]
        history = [r['arrived'] for r in trace[:cursor]]
        tick = time.perf_counter()
        if policy == 'all_large':
            model = '4B'
        elif policy == 'AdaInfer' and not admitted:
            model = '0.6B'
        else:
            route = 'reserve' if policy in ('AdaInfer', 'reserve_ungated') else policy
            model = original.select(route, head, waiting, now, history, profiles,
                                    {'normal': DEADLINES['routine'], 'recovery': DEADLINES['recovery']})[0]
        overhead = time.perf_counter() - tick
        row = query(capture, model, cases[head['id']])
        finished = time.perf_counter() - origin
        events.append(dict(row, **head, finished_s=finished, dispatch_s=now,
                           response_s=finished-head['arrived'], queue_s=now-head['arrived'],
                           timely=finished <= head['due'], controller_s=overhead))
    return events


def summarize(rows, core):
    successes = sum(r['correct'] and r['timely'] for r in rows)
    groups = {kind: [r for r in rows if r['kind'] == kind] for kind in DEADLINES}
    return dict(n=len(rows), timely_correct=successes / len(rows),
                timely_correct_goodput=successes / rows[-1]['finished_s'],
                response_s={f'p{p}': core.percentile([r['response_s'] for r in rows], p/100) for p in (50, 95, 99)},
                total_worker_s=sum(r['latency_ms'] / 1000 for r in rows),
                large_calls=sum(r['model'] == '4B' for r in rows),
                controller_p95_s=core.percentile([r['controller_s'] for r in rows], .95),
                by_kind={k: dict(n=len(g), accuracy=sum(r['correct'] for r in g)/len(g),
                                 deadline_miss=sum(not r['timely'] for r in g)/len(g)) for k, g in groups.items()})


def live(capture, data, rows, admitted, output, core_dir):
    sys.path.insert(0, str(core_dir / 'ccf_b_20261201'))
    import opportunity as original
    import core

    samples = {(mode, model): [(rows['calibration', case['id'], model]['latency_ms'] / 1000,
                               rows['calibration', case['id'], model]['correct'])
                              for case in data['calibration'] if (case['kind'] == 'recovery') == (mode == 'recovery')]
               for mode in ('normal', 'recovery') for model in MODELS}
    profiles = core.profiles(samples)
    reference = statistics.mean(r[0] for mode in ('normal', 'recovery') for r in samples[mode, '0.6B'])
    nominal_load = .7
    cases = {c['id']: c for c in data['evaluation']}
    policies = POLICIES if admitted else (*POLICIES, 'reserve_ungated')
    summaries = []
    for i, seed in enumerate(SEEDS):
        for workload in WORKLOADS:
            trace = case_mix(data['evaluation'], workload, seed, reference / nominal_load)
            order = (*policies[i:], *policies[:i])
            for policy in order:
                path = output / f'e3_2_{workload}_{seed}_{policy}.jsonl'
                raw = prior(path)
                if raw and (len(raw) != len(trace) or [r['id'] for r in raw] != [r['id'] for r in trace]):
                    raise RuntimeError(f'Incomplete or inconsistent trace {path}')
                if not raw:
                    raw = run_series(capture, cases, trace, policy, profiles, admitted, original)
                    temporary = path.with_suffix('.partial')
                    temporary.write_text(''.join(json.dumps(r) + '\n' for r in raw), encoding='utf-8')
                    temporary.replace(path)
                summaries.append(dict(seed=seed, workload=workload, policy=policy, **summarize(raw, core)))
                print('E3.2', len(summaries), workload, policy, flush=True)
    marker(output / 'e3_2.done', rows=summaries, schedule_reference_s=reference,
           nominal_load=nominal_load, quality_gate=admitted)


def run_pair(args, data, metadata, output, alt_weights=None):
    output.mkdir(parents=True, exist_ok=True)
    args.active_pair = 'Qwen2.5' if alt_weights else 'Qwen3'
    ports = dict(zip(MODELS, (18293, 18294)))
    commands = {}
    for model, port in ports.items():
        cmd = list(metadata['commands'][model])
        cmd[cmd.index('--port') + 1] = str(port)
        if alt_weights:
            cmd[cmd.index('-m') + 1] = str(alt_weights[model])
        commands[model] = cmd
    names = ('Qwen2.5-1.5B', 'Qwen2.5-7B') if alt_weights else ('Qwen3-0.6B', 'Qwen3-4B')
    marker(output / 'metadata.json', model_aliases=dict(zip(MODELS, names)), commands=commands)
    with ExitStack() as stack:
        telemetry = Telemetry(output)
        stack.callback(telemetry.close)
        capture = Capture(args, telemetry, ports)
        for model, port in ports.items():
            cmd = commands[model]
            logfile = stack.enter_context((output / f'llama_{model}.log').open('a', encoding='utf-8'))
            server = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT)
            stack.callback(stop, server)
            for attempt in range(240):
                if server.poll() is not None:
                    raise RuntimeError(f'Server failed: {model}')
                try:
                    if get(port, 'health').get('status') == 'ok':
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise RuntimeError(f'Server unavailable: {model}')
            query(capture, model, data['calibration'][0])
        rows, admitted = assess(capture, output, data)
        if args.live_core and (admitted or not alt_weights):
            live(capture, data, rows, admitted, output, args.live_core)
    return admitted


def main(args):
    wait_for_mark(args.e1 / 'campaign.done')
    content = args.dataset.read_bytes()
    if sha256(content).hexdigest() != DATASET_SHA256:
        raise ValueError('AIoT dataset checksum mismatch')
    data = json.loads(content)
    if set(data['manifest']['calibration']['homes']) & set(data['manifest']['evaluation']['homes']):
        raise ValueError('HomeBench split contamination')
    metadata = json.loads((args.e1 / 'metadata.json').read_text())
    admitted = run_pair(args, data, metadata, args.output)
    fallback = None
    if args.fallback_weights is None and args.live_core:
        available = args.live_core / 'tjsc_p0_20261204' / 'weights'
        if (available.parent / 'weights.done').exists():
            args.fallback_weights = available
    if not admitted and args.fallback_weights:
        root = args.fallback_weights
        weights = dict(zip(MODELS, (root / 'qwen2.5-1.5b-instruct-q4_k_m.gguf',
                                    root / 'qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf')))
        for weight in (*weights.values(), root / 'qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf'):
            if not weight.is_file():
                raise FileNotFoundError(weight)
        fallback = run_pair(args, data, metadata, args.output / 'qwen25', weights)
    marker(args.output / 'campaign.done', primary_gate=admitted, fallback_gate=fallback, finished=time.time())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('e1', 'dataset', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--live-core', type=Path)
    p.add_argument('--fallback-weights', type=Path)
    a = p.parse_args()
    try:
        main(a)
    except Exception as exc:
        a.output.mkdir(parents=True, exist_ok=True)
        marker(a.output / 'campaign.failed', error=str(exc), finished=time.time())
        raise
