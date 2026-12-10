#!/usr/bin/env python3
"""E2 cost-only replay using measured cells and previously graded ALFWorld outcomes."""
import argparse
from collections import defaultdict
import json
import random
import statistics
import sys
from pathlib import Path

from measure_phases import cases_from, marker, prior

SEEDS = (2026120901, 2026120902, 2026120903)
MODELS = ('0.6B', '4B')
LOADS = (.4, .7, .9, 1.15)
DEADLINES = {'normal': 1.5, 'recovery': 4.0}
POLICIES = ('all_small', 'all_large', 'fixed', 'slack', 'h4', 'opportunity',
            'AdaInfer', 'reserve_ungated', 'AdaInfer_length', 'reserve_length_ungated')
SHAPES = {
    'W1': ((128, 8), (256, 16), (256, 32)),
    'W2': ((1024, 8), (2048, 16), (4096, 32)),
    'W3': ((128, 128), (256, 256), (512, 64)),
}
SHAPES['W4'] = tuple(cell for rows in SHAPES.values() for cell in rows)
REGIMES = ('short_long', 'long_short', 'periodic', 'long_burst')


def shape_set(regime, i, n):
    if regime in SHAPES:
        return SHAPES[regime]
    if regime == 'short_long':
        long = i >= n // 2
    elif regime == 'long_short':
        long = i < n // 2
    elif regime == 'periodic':
        long = (i // 16) % 2 == 1
    else:
        long = n * 3 // 8 <= i < n * 5 // 8
    return SHAPES['W2' if long else 'W1']


def run_case(trace, policy, durations, profile, outcomes, baseline, gate, estimates, core):
    # Cost prediction uses arrived requests and historical arrival gaps.
    history = []
    events = []
    cursor = 0
    now = 0.0
    false_upgrades = false_rejections = 0
    for index, head in enumerate(trace):
        now = max(now, head['arrival'])
        while cursor < len(trace) and trace[cursor]['arrival'] <= now + 1e-12:
            history.append(trace[cursor]['arrival'])
            cursor += 1
        waiting = trace[index + 1:cursor]
        if policy == 'all_large':
            model = MODELS[1]
        elif policy in ('AdaInfer', 'AdaInfer_length', 'reserve_ungated', 'reserve_length_ungated'):
            if not gate and policy.startswith('AdaInfer'):
                model = MODELS[0]
            elif policy in ('AdaInfer', 'reserve_ungated'):
                model = baseline.select('reserve', head, waiting, now, history, profile, DEADLINES)[0]
            else:
                slack = head['due'] - now
                downstream = next((r for r in waiting if r['mode'] == 'normal'), None)
                gaps = [b - a for a, b in zip(history, history[1:])]
                residuals = [gap - (now - history[-1]) for gap in gaps if gap >= now - history[-1]]
                residual = statistics.median(residuals) if residuals else 0.0
                reserve_deadline = downstream['due'] - now if downstream else DEADLINES['normal'] + residual
                reserve_small = estimates[MODELS[0], downstream['shape']] if downstream else profile['normal', MODELS[0]].p90
                large = estimates[MODELS[1], head['shape']]
                admit = (head['mode'] == 'recovery' and len(history) >= 2
                         and large <= slack and large + reserve_small <= reserve_deadline)
                model = MODELS[int(admit)]
        else:
            model = baseline.select(policy, head, waiting, now, history, profile, DEADLINES)[0]
        duration = durations[model, head['shape']]
        correct = outcomes[head['id'], model]
        timely = now + duration <= head['due'] + 1e-12
        small, large = MODELS
        if head['mode'] == 'recovery':
            false_upgrades += model == large and not timely
            false_rejections += (model == small and outcomes[head['id'], large] and not correct
                                 and now + durations[large, head['shape']] <= head['due'])
        events.append((head['mode'], model, duration, correct, timely, now + duration - head['arrival']))
        now += duration
    n = len(events)
    successes = sum(x[3] and x[4] for x in events)
    normal = [x for x in events if x[0] == 'normal']
    recovery = [x for x in events if x[0] == 'recovery']
    return dict(n=n, timely_correct=successes / n, goodput=successes / now,
                routine_miss=sum(not x[4] for x in normal) / len(normal),
                recovery_accuracy=sum(x[3] for x in recovery) / len(recovery),
                worker_s=sum(x[2] for x in events), large_calls=sum(x[1] == MODELS[1] for x in events),
                p95_s=core.percentile([x[5] for x in events], .95), late_upgrades=false_upgrades,
                locally_feasible_rejected_correct_upgrades=false_rejections)


def main(args):
    inputs = args.core_dir / 'tjsc_p0_20261204'
    baseline_dir = args.core_dir / 'ccf_b_20261201'
    sys.path.insert(0, str(baseline_dir))
    import opportunity as baseline
    import core

    cases = cases_from(inputs)
    paths = {role: args.old_results / f'{role}_outcomes.jsonl' for role in cases}
    previous = {}
    for role, path in paths.items():
        previous[role] = {(r['id'], r['model']): r for r in prior(path)}
        assert len(previous[role]) == len(cases[role]) * 2
    samples = {(mode, m): [(previous['calibration'][c['id'], m]['latency_s'],
                             previous['calibration'][c['id'], m]['correct'])
                            for c in cases['calibration'] if c['mode'] == mode]
               for m in MODELS for mode in DEADLINES}
    profile = core.profiles(samples)
    gate_data = json.loads((args.old_results / 'calibration_summary.json').read_text())
    gate = gate_data['admitted']
    measured = defaultdict(dict)
    assert args.sweep.with_suffix('.done').exists(), 'The raw sweep is still incomplete'
    for row in prior(args.sweep):
        cell = (row['input_tokens'], row['cap'])
        if row['cap'] != row['output_tokens']:
            raise ValueError(f'Inconsistent fixed-length cell {cell}')
        measured[row['model'], cell][row['replicate']] = row['latency_ms'] / 1000
    assert len(measured) == 72 and all(set(r) == set(range(5)) for r in measured.values())
    # Reserve one independent repetition for the duration replay. Cost-only labels
    # come from the original task and are kept fixed across context interventions.
    durations = {cell: times[4] for cell, times in measured.items()}
    estimates = {cell: core.percentile([times[i] for i in range(4)], .9) for cell, times in measured.items()}
    outcomes = {key: row['correct'] for key, row in previous['evaluation'].items()}
    reference = statistics.mean(measured[MODELS[0], shape][i] for shape in SHAPES['W4'] for i in range(4))
    results = []
    n = 128
    for seed in SEEDS:
        rr = random.Random(seed)
        pool = {mode: sorted(c['id'] for c in cases['evaluation'] if c['mode'] == mode) for mode in DEADLINES}
        ids, gaps, fractions, modes = [], [], [], []
        for mode in pool:
            rr.shuffle(pool[mode])
        mode_order = list(DEADLINES) * (n // 2)
        rr.shuffle(mode_order)
        for mode in mode_order:
            ids.append(pool[mode].pop())
            modes.append(mode)
            gaps.append(rr.expovariate(1.0))
            fractions.append(rr.random())
        for load in LOADS:
            arrivals = [0.0]
            for gap in gaps[1:]:
                arrivals.append(arrivals[-1] + gap * reference / load)
            for condition in (*SHAPES, *REGIMES):
                trace = []
                for i, (task, mode, arrival, fraction) in enumerate(zip(ids, modes, arrivals, fractions)):
                    options = shape_set(condition, i, n)
                    shape = options[int(fraction * len(options))]
                    trace.append(dict(id=task, mode=mode, arrival=arrival, due=arrival + DEADLINES[mode], shape=shape))
                comparisons = {p: run_case(trace, p, durations, profile, outcomes, baseline, gate, estimates, core)
                               for p in POLICIES}
                results.append(dict(seed=seed, nominal_load=load, workload=condition, policies=comparisons))
    errors = {f'{m}/{length}/{cap}': {
        'actual_s': t, 'length_p90_s': estimates[m, (length, cap)],
        **{f'fixed_{mode}_p90_s': profile[mode, m].p90 for mode in DEADLINES}}
        for (m, (length, cap)), t in durations.items()}
    marker(args.output, experiment='E2 cost-only measured-duration replay',
           outcome_source='frozen prior ALFWorld action labels; no labels for expanded prompts',
           repetitions=dict(fit=[0, 1, 2, 3], replay=[4]),
           fixed_p90_and_quality_gate=gate_data, reference_small_s=reference,
           per_cell_holdout=errors, results=results)
    print('REPLAY_DONE', len(results), 'paired conditions;', len(POLICIES), 'policies')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('core-dir', 'old-results', 'sweep', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())
