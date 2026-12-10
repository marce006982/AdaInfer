#!/usr/bin/env python3
"""Validate measured-duration replay with real, length-changing virtual-gateway requests."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from measure_aiot import DATASET_SHA256, POLICIES, SEEDS, home_stat, wait_for_mark
from measure_phases import Capture, MODELS, Telemetry, append, get, marker, prior, stop

ALPHABET = 'ABCDEF'
SYSTEM = 'You are a virtual facility controller. Follow the exact response format.'
CONDITIONS = ('W4', 'short_long')
DEADLINES = {'normal': 1.5, 'recovery': 4.0}


def expand(capture, fixture, mode, condition):
    state = fixture['execution']
    rows = []
    for label, route in zip(ALPHABET, state['routes']):
        rows.append((label, int(route['room'] == state['room']), int(route['available']),
                     int(route['permitted']), route['rated_w'], route['battery_pct']))
    status = '\n'.join(','.join(map(str, r)) for r in rows)
    if mode == 'recovery':
        power, battery = state['power_max'], state['battery_min']
        goal = f'Pick lowest W route where local=available=allowed=1, W<={power}, charge>={battery}.'
        eligible = [r for r in rows if r[1:4] == (1, 1, 1) and r[4] <= power and r[5] >= battery]
        expected = min(eligible, key=lambda r: r[4])[0]
    else:
        goal = 'Report the route with highest charge among local, available and allowed routes.'
        eligible = [r for r in rows if r[1:4] == (1, 1, 1)]
        expected = max(eligible, key=lambda r: r[5])[0]
    long_report = condition == 'W3'
    response = ('First line: one route letter. Then print all six route rows exactly as given, '
                'one row per line, for the diagnostic record.' if long_report else 'Reply with the route letter only.')
    request = f'Latest routes (id,local,available,allowed,W,charge):\n{status}\n{goal}\n{response}'
    cap = 192 if long_report else 16
    tick_goal = random.Random(fixture['id'] + '/log').choice((1280, 2240, 3700))

    def chat(log):
        return (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n'
                f'{log}{request}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')

    if condition == 'W2':
        # Historical readings describe the same route table with simulated charge
        # and connectivity variation. The latest snapshot governs the decision.
        rr = random.Random(fixture['id'])
        history = []
        for index in range(150):
            label, local, available, allowed, watts, charge = rr.choice(rows)
            measured = max(0, min(100, charge + rr.randint(-18, 18)))
            sample = (f't-{150-index}s route {label} signal {rr.randint(43, 91)}% '
                      f'available {available ^ int(rr.random() < .19)} charge {measured}% '
                      f'W {max(1, watts + rr.randint(-6, 6))}')
            history.append(sample)
        archive = '\n'.join(history)
        tokens = capture.tokens('0.6B', archive, special=False)[:tick_goal]
        archive = get(capture.ports['0.6B'], 'detokenize', {'tokens': tokens})['content']
        log = f'Archived telemetry (latest snapshot below supersedes it):\n{archive}\n'
    else:
        log = ''
    ids = capture.tokens('0.6B', chat(log), special=True)
    other = capture.tokens('4B', chat(log), special=True)
    if ids != other or len(ids) + cap > 4608:
        raise RuntimeError('Tokenizers differ or prompt exceeds context window')
    if condition == 'W2' and not 1024 <= len(ids) <= 4096:
        raise RuntimeError(f'Unexpected W2 context length {len(ids)}')
    if condition == 'W3' and not 128 <= len(ids) <= 512:
        raise RuntimeError(f'Unexpected W3 context length {len(ids)}')
    if condition == 'W1' and not 128 <= len(ids) <= 256:
        raise RuntimeError(f'Unexpected W1 context length {len(ids)}')
    return dict(id=f'{fixture["id"]}/{mode}/{condition}', home_id=fixture['home_id'], mode=mode,
                variant=condition, tokens=ids, cap=cap, expected=expected,
                required_diagnostics=status if long_report else None)


def run_inference(capture, model, row):
    output = capture.infer(model, row['tokens'], row['cap'])
    text = output['output'].strip()
    lines = text.splitlines()
    choice = lines[0].strip() if lines else ''
    correct = choice == row['expected']
    diagnostics = row['required_diagnostics']
    complete = correct and (diagnostics is None or '\n'.join(lines[1:]).replace(' ', '') == diagnostics)
    return dict(output, correct=correct, full_diagnostic_correct=complete,
                home_id=row['home_id'], id=row['id'], mode=row['mode'], variant=row['variant'])


def make_trace(pool, seed, condition, gap):
    n = 64
    rr = random.Random(seed)
    modes = list(DEADLINES) * (n // 2)
    rr.shuffle(modes)
    by_mode = {m: sorted(ref for ref, cm in pool if cm == m) for m in DEADLINES}
    for rows in by_mode.values():
        rr.shuffle(rows)
    gaps = random.Random(seed ^ 101)
    arrival = 0.0
    traces = []
    for i, mode in enumerate(modes):
        ref = by_mode[mode].pop()
        shape = rr.choice(('W1', 'W2', 'W3')) if condition == 'W4' else ('W1' if i < n / 2 else 'W2')
        traces.append((mode, ref, shape, arrival))
        arrival += gaps.expovariate(1/gap)
    return traces


def calibrate_mixed_load(capture, cal, prepared, rows, output):
    # Use one fixture per calibration home so every home has the same weight.
    fixtures = {}
    for fixture in sorted(cal, key=lambda f: f['id']):
        fixtures.setdefault(fixture['home_id'], fixture)
    raw = output / 'load_calibration.jsonl'
    measured = {(r['id'], r['model']): r for r in prior(raw)}
    service = {label: [] for label in ('W1', 'W2', 'W3')}
    for fixture in fixtures.values():
        for mode in DEADLINES:
            short_case = prepared[fixture['id'], mode]
            service['W1'].append(rows[short_case['id'], '0.6B']['latency_ms'] / 1000)
            for shape in ('W2', 'W3'):
                expected_id = f"{fixture['id']}/{mode}/{shape}"
                key = (expected_id, '0.6B')
                if key not in measured:
                    item = expand(capture, fixture, mode, shape)
                    measured[key] = run_inference(capture, '0.6B', item)
                    append(raw, measured[key])
                service[shape].append(measured[key]['latency_ms'] / 1000)
    mean = {shape: statistics.mean(times) for shape, times in service.items()}
    workload_means = {'W4': statistics.mean(mean.values()),
                      'short_long': statistics.mean((mean['W1'], mean['W2']))}
    target_max_load = .70
    gap = max(workload_means.values()) / target_max_load
    design = {'n_calibration_homes': len(fixtures), 'mean_seconds_per_shape': mean,
              'workload_seconds_per_request': workload_means, 'base_gap_s': gap,
              'target_max_load': target_max_load,
              'estimated_load_by_workload': {k: v / gap for k, v in workload_means.items()}}
    marker(output / 'mixed_load_design.json', **design)
    print('E2 MIXED-LOAD DESIGN', json.dumps(design), flush=True)
    return design


def run(capture, cal, evaluation, output, original, core):
    raw = output / 'calibration.jsonl'
    rows = {(r['id'], r['model']): r for r in prior(raw)}
    schedule = [(fixture, m, model) for fixture in cal for m in DEADLINES for model in MODELS]
    random.Random(SEEDS[0]).shuffle(schedule)
    prepared = {}
    for fixture, mode, model in schedule:
        item = (fixture['id'], mode)
        if item not in prepared:
            prepared[item] = expand(capture, fixture, mode, 'W1')
        case = prepared[item]
        key = (case['id'], model)
        if key not in rows:
            rows[key] = run_inference(capture, model, case)
            append(raw, rows[key])
    paired = [[rows[c['id'], model] for model in MODELS] for c in prepared.values() if c['mode'] == 'recovery']
    p, ci = home_stat(paired)
    admitted = p <= .05 and sum(b['correct'] - a['correct'] for a,b in paired) > 0
    samples = {(m, model): [(rows[c['id'], model]['latency_ms']/1000, rows[c['id'], model]['correct'])
                             for c in prepared.values() if c['mode'] == m]
               for m in DEADLINES for model in MODELS}
    profile = core.profiles(samples)
    load_design = calibrate_mixed_load(capture, cal, prepared, rows, output)
    gap = load_design['base_gap_s']
    policies = POLICIES if admitted else (*POLICIES, 'reserve_ungated')
    pool = {(f['id'], m): f for f in evaluation for m in DEADLINES}
    cache = {}
    summaries = []
    for j, seed in enumerate(SEEDS):
        for condition in CONDITIONS:
            matched = make_trace(pool, seed, condition, gap)
            for mode, ref, shape, arrival in matched:
                if (ref, mode, shape) not in cache:
                    cache[ref, mode, shape] = expand(capture, pool[ref, mode], mode, shape)
            for policy in (*policies[j:], *policies[:j]):
                file = output / f'{condition}_{seed}_{policy}.jsonl'
                saved = prior(file)
                if not saved:
                    saved = []
                    origin = time.perf_counter()
                    for i, (mode, ref, shape, arrival) in enumerate(matched):
                        time.sleep(max(0, origin + arrival - time.perf_counter()))
                        now = time.perf_counter() - origin
                        head = dict(mode=mode, arrived=arrival, due=arrival + DEADLINES[mode])
                        history = [e[3] for e in matched if e[3] <= now]
                        waiting = [dict(mode=m, arrived=a, due=a+DEADLINES[m]) for m, _, _, a in matched[i+1:] if a <= now]
                        if policy == 'all_large':
                            model = '4B'
                        elif policy == 'AdaInfer' and not admitted:
                            model = '0.6B'
                        else:
                            selector = 'reserve' if policy in ('AdaInfer', 'reserve_ungated') else policy
                            model = original.select(selector, head, waiting, now, history, profile, DEADLINES)[0]
                        event = run_inference(capture, model, cache[ref, mode, shape])
                        finish = time.perf_counter() - origin
                        saved.append(dict(event, arrival=arrival, due=head['due'], finish=finish,
                                          response_s=finish-arrival, timely=finish <= head['due']))
                    temporary = file.with_suffix('.unfinished')
                    temporary.write_text(''.join(json.dumps(r) + '\n' for r in saved), encoding='utf-8')
                    temporary.replace(file)
                assert [r['id'] for r in saved] == [cache[ref, mode, shape]['id'] for mode, ref, shape, _ in matched]
                summaries.append(dict(seed=seed, condition=condition, policy=policy,
                                      timely_correct=sum(r['timely'] and r['correct'] for r in saved)/len(saved),
                                      long_report_pass=sum(r['full_diagnostic_correct'] for r in saved if r['variant'] == 'W3'),
                                      long_report_n=sum(r['variant'] == 'W3' for r in saved),
                                      p95_s=core.percentile([r['response_s'] for r in saved], .95),
                                      large_calls=sum(r['model'] == '4B' for r in saved),
                                      realized_service_to_arrival_span=sum(r['latency_ms'] for r in saved) /
                                      (1000 * (saved[-1]['arrival'] - saved[0]['arrival']))))
                print('E2 online', len(summaries), condition, policy, flush=True)
    marker(output / 'campaign.done', matched_runs=len(summaries), base_gap_s=gap, gate=admitted,
           calibration_p=p, calibration_ci=ci, load_design=load_design, summary=summaries)


def main(args):
    wait_for_mark(args.e1 / 'campaign.done')
    args.output.mkdir(parents=True, exist_ok=True)
    payload = args.dataset.read_bytes()
    if sha256(payload).hexdigest() != DATASET_SHA256:
        raise ValueError('AIoT fixture checksum mismatch')
    data = json.loads(payload)
    source = {k: [r for r in data[k] if r['kind'] == 'recovery'] for k in ('calibration', 'evaluation')}
    sys.path.insert(0, str(args.live_core / 'ccf_b_20261201'))
    import opportunity as original
    import core
    metadata = json.loads((args.e1 / 'metadata.json').read_text())
    ports = dict(zip(MODELS, (18295, 18296)))
    with ExitStack() as stack:
        telemetry = Telemetry(args.output)
        stack.callback(telemetry.close)
        for model, port in ports.items():
            cmd = list(metadata['commands'][model])
            cmd[cmd.index('--port') + 1] = str(port)
            f = stack.enter_context((args.output / f'server_{model}.log').open('a', encoding='utf-8'))
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            stack.callback(stop, proc)
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f'{model} server stopped before health check')
                try:
                    if get(port, 'health').get('status') == 'ok':
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise RuntimeError(f'{model} startup timeout')
        capture = Capture(args, telemetry, ports)
        fixture = source['calibration'][0]
        for model in MODELS:
            for shape in ('W1', 'W2', 'W3'):
                initial = expand(capture, fixture, 'recovery', shape)
                actual = run_inference(capture, model, initial)
                print('E2 warmup', model, shape, actual['input_tokens'], actual['output_tokens'], flush=True)
        run(capture, source['calibration'], source['evaluation'], args.output, original, core)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('e1', 'dataset', 'output', 'live-core'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        marker(args.output / 'campaign.failed', error=str(exc), finished=time.time())
        raise
