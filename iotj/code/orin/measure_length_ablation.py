#!/usr/bin/env python3
"""E2.3 paired live ablation, changing only the inference-time estimate."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import statistics as stats
import sys
import time
from types import SimpleNamespace

from measure_aiot import DATASET_SHA256, SYSTEM, case_mix, query, run_series, summarize
from measure_contention import start_servers
from measure_phases import MODELS, marker, prior

SEEDS = (2026121001, 2026121002, 2026121003)
WORKLOADS = ('W2', 'W4')
POLICIES = ('fixed_p90', 'length_p90')
LOAD = 0.70
MIN_RESIDUALS = 12


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit_calibration(rows, cases, core):
    grouped = defaultdict(list)
    staged = defaultdict(list)
    seen = set()
    for row in rows:
        case = cases[row['id']]
        model = row['model']
        key = (case['id'], model)
        if key in seen or row['cap'] != case['cap']:
            raise ValueError(f'Invalid calibration record {key}')
        seen.add(key)
        mode = 'recovery' if case['kind'] == 'recovery' else 'normal'
        grouped[mode, model].append((row['latency_ms'] / 1000, row['correct']))
        staged[model].append((mode, row))
    if seen != {(c, m) for c in cases for m in MODELS}:
        raise ValueError('Unpaired calibration cases')
    fixed = core.profiles(grouped)
    slopes = {}
    intercepts = {}
    for model, samples in staged.items():
        points = [(r['input_tokens'], r['prefill_ms'] / 1000) for _, r in samples]
        slopes[model] = max(0.0, stats.median((b[1] - a[1]) / (b[0] - a[0])
                                               for a, b in combinations(points, 2) if b[0] != a[0]))
        residuals = defaultdict(list)
        for mode, row in samples:
            residuals[mode, row['cap']].append(row['latency_ms'] / 1000 - slopes[model] * row['input_tokens'])
        for (mode, cap), values in residuals.items():
            if len(values) >= MIN_RESIDUALS:
                intercepts[mode, model, cap] = core.percentile(values, .9)
    return fixed, slopes, intercepts


def estimate(mode, model, tokens, cap, fixed, slopes, intercepts):
    key = (mode, model, cap)
    if key not in intercepts:
        return fixed[mode, model].p90
    return max(.001, slopes[model] * tokens + intercepts[key])


def overrides(capture, cases, fixed, slopes, intercepts):
    replacements = {}
    for case_id, case in cases.items():
        mode = 'recovery' if case['kind'] == 'recovery' else 'normal'
        model = MODELS[1] if mode == 'recovery' else MODELS[0]
        message = (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n'
                   f'<|im_start|>user\n{case["prompt"]}<|im_end|>\n'
                   '<|im_start|>assistant\n<think>\n\n</think>\n\n')
        tokens = len(capture.tokens(model, message, special=True))
        cost = estimate(mode, model, tokens, case['cap'], fixed, slopes, intercepts)
        replacements[case_id] = replace(fixed[mode, model], p90=cost)
    return replacements


def adapter(original, replacement):
    def select(policy, head, waiting, now, history, profile, deadlines):
        if head['mode'] == 'normal':
            return original.select(policy, head, waiting, now, history, profile, deadlines)
        profile = profile.copy()
        profile['recovery', MODELS[1]] = replacement[head['id']]
        routine = next((request for request in waiting if request['mode'] == 'normal'), None)
        if routine is not None:
            profile['normal', MODELS[0]] = replacement[routine['id']]
        return original.select(policy, head, waiting, now, history, profile, deadlines)
    return SimpleNamespace(select=select)


def verify_trace(rows, trace):
    fields = ('index', 'id', 'arrived', 'due', 'kind', 'mode')
    if len(rows) != len(trace) or any(any(r[k] != q[k] for k in fields) for r, q in zip(rows, trace)):
        raise ValueError('Live output does not match input trace')
    if any(r['kind'] != 'recovery' and r['model'] != MODELS[0] for r in rows):
        raise ValueError('A control arm changed the routine-model rule')


def predictive_audit(rows, fixed, slopes, intercepts):
    grouped = defaultdict(list)
    for row in rows:
        mode = 'recovery' if row['kind'] == 'recovery' else 'normal'
        model = row['model']
        grouped[mode, model].append((row['latency_ms'] / 1000, fixed[mode, model].p90,
                                     estimate(mode, model, row['input_tokens'], row['cap'],
                                              fixed, slopes, intercepts)))
    report = {}
    for group, rows in grouped.items():
        report['/'.join(group)] = {}
        for tag, index in zip(POLICIES, (1, 2)):
            error = [row[0] - row[index] for row in rows]
            report['/'.join(group)][tag] = {'n': len(error), 'mae_ms': 1000 * stats.mean(map(abs, error)),
                                            'pinball_90_ms': 1000 * stats.mean(max(.9 * x, -.1 * x) for x in error),
                                            'p90_coverage': sum(x <= 0 for x in error) / len(error)}
    return report


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    path = args.e3 / 'e3_1.jsonl'
    gate = json.loads((args.e3 / 'e3_1.done').read_text())['recovery_gate']
    if not gate:
        raise RuntimeError('The frozen AIoT model pair did not pass calibration admission')
    if digest(args.dataset) != DATASET_SHA256:
        raise ValueError('AIoT dataset checksum changed')
    data = json.loads(args.dataset.read_text())
    sys.path.insert(0, str(args.live_core / 'ccf_b_20261201'))
    import opportunity as original
    import core

    rows = prior(path)
    fit = [r for r in rows if r['role'] == 'calibration']
    fixed, slopes, intercepts = fit_calibration(fit, {r['id']: r for r in data['calibration']}, core)
    reference = stats.mean(t for m in ('normal', 'recovery') for t, _ in fixed[m, MODELS[0]].samples)
    traces = {(w, seed): case_mix(data['evaluation'], w, seed, reference / LOAD)
              for w in WORKLOADS for seed in SEEDS}
    design = dict(source_sha256=digest(Path(__file__)), dataset_sha256=DATASET_SHA256,
                  profile_source_sha256=digest(path), seeds=SEEDS, workloads=WORKLOADS,
                  policies=POLICIES, requests_per_trace=len(next(iter(traces.values()))),
                  nominal_load=LOAD, reference_s=reference, slope_s_per_input_token=slopes,
                  fixed_p90_s={'/'.join(k): v.p90 for k, v in fixed.items()},
                  residual_p90_s={'/'.join(map(str, k)): v for k, v in intercepts.items()},
                  methodology='Nonnegative Theil-Sen slope of prefill vs input tokens plus P90 of service-minus-slope by model, mode and configured output cap. Unseen arrivals use the existing fixed profile.')
    frozen = output / 'design.json'
    if frozen.exists() and json.loads(frozen.read_text()) != json.loads(json.dumps(design)):
        raise RuntimeError('The experiment design changed since the existing runs')
    marker(frozen, **design)
    metadata = json.loads((args.e3 / 'metadata.json').read_text())
    cases = {c['id']: c for c in data['evaluation']}
    print('DESIGN', len(traces), 'pairs', design['requests_per_trace'], 'requests per arm',
          flush=True)
    with ExitStack() as stack:
        capture = start_servers(args, output, metadata, stack)
        capture.args.active_pair = 'Qwen3'
        for model in MODELS:
            for case in data['calibration'][:2]:
                query(capture, model, case)
        replacement = overrides(capture, cases, fixed, slopes, intercepts)
        conditional = adapter(original, replacement)
        summary = []
        for i, ((workload, seed), trace) in enumerate(traces.items()):
            for pol in POLICIES[::(-1 if i % 2 else 1)]:
                file = output / f'{workload}_{seed}_{pol}.jsonl'
                raw = prior(file)
                if not raw:
                    selector = original if pol == 'fixed_p90' else conditional
                    raw = run_series(capture, cases, trace, 'AdaInfer', fixed, gate, selector)
                    verify_trace(raw, trace)
                    tmp = file.with_suffix('.partial')
                    tmp.write_text(''.join(json.dumps(r) + '\n' for r in raw), encoding='utf-8')
                    tmp.replace(file)
                verify_trace(raw, trace)
                result = dict(workload=workload, seed=seed, policy=pol, **summarize(raw, core))
                summary.append(result)
                print('ONLINE', len(summary), workload, seed, pol, result['timely_correct'],
                      result['large_calls'], round(raw[-1]['finished_s'], 2), flush=True)
    marker(output / 'campaign.done', rows=summary, design=design,
           held_out_profile=predictive_audit([r for r in rows if r['role'] == 'evaluation'], fixed, slopes, intercepts),
           completed_unix=time.time())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('e3', 'output', 'dataset', 'live-core'):
        parser.add_argument('--' + name, type=Path, required=True)
    opts = parser.parse_args()
    try:
        run(opts)
    except Exception as e:
        opts.output.mkdir(parents=True, exist_ok=True)
        marker(opts.output / 'campaign.failed', error=str(e), timestamp=time.time())
        raise
