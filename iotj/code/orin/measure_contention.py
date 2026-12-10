#!/usr/bin/env python3
"""E3.4 real shared-GPU interference from a separate CUDA image-processing process."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

from measure_aiot import SEEDS, case_mix, run_series, summarize, wait_for_mark
from measure_phases import Capture, MODELS, Telemetry, get, marker, prior, stop

CONDITIONS = {'F0': 0, 'F1': .15, 'F2': .35, 'F3': .60, 'F4': .70}
POLICIES = ('all_small', 'slack', 'AdaInfer')


def start_servers(args, output, metadata, stack):
    ports = dict(zip(MODELS, (18297, 18298)))
    monitor = Telemetry(output)
    stack.callback(monitor.close)
    for model, port in ports.items():
        command = list(metadata['commands'][model])
        command[command.index('--port') + 1] = str(port)
        handle = stack.enter_context((output / f'llama_{model}.log').open('a', encoding='utf-8'))
        proc = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
        stack.callback(stop, proc)
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f'{model} server terminated')
            try:
                if get(port, 'health').get('status') == 'ok':
                    break
            except OSError:
                time.sleep(.5)
        else:
            raise RuntimeError(f'{model} health check timed out')
    return Capture(args, monitor, ports)


def run_pair(args, capture, cases, trace, mode, policy, period, visual_path, profile, gate, original, core):
    with ExitStack() as stack:
        if mode != 'F0':
            active = mode == 'F4' and 'burst' or 'steady'
            horizon = trace[-1]['arrived'] + 300
            cmd = [str(args.binary), active, str(period), str(horizon), str(visual_path)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
            stack.callback(stop, proc)
            if proc.stdout.readline().strip() != 'READY':
                raise RuntimeError(f'The CUDA task failed during initialization in {mode}')
        start = time.perf_counter()
        llm = run_series(capture, cases, trace, policy, profile, gate, original)
        elapsed = time.perf_counter() - start
    result = summarize(llm, core)
    foreground = []
    if mode != 'F0':
        foreground = [r for r in prior(visual_path) if r['finished_s'] <= elapsed]
        if not foreground:
            raise RuntimeError(f'Missing CUDA observations in {mode}')
        delay = [row['finished_s'] - row['scheduled_s'] for row in foreground]
        result.update(vision_jobs=len(foreground), vision_p95_s=core.percentile(delay, .95),
                      vision_deadline_miss=sum(t > r['deadline_s'] for t, r in zip(delay, foreground))/len(delay))
    return result, llm


def main(args):
    wait_for_mark(args.e3 / 'campaign.done')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.live_core / 'ccf_b_20261201'))
    import opportunity as original
    import core
    baseline = output / 'visual_alone.jsonl'
    if not baseline.exists():
        subprocess.run([args.binary, 'steady', '.04', '6', baseline], check=True, timeout=30)
    stand_alone = prior(baseline)
    unit = statistics.median(row['service_s'] for row in stand_alone)
    if not math.isfinite(unit) or unit <= 0:
        raise RuntimeError('Invalid standalone image-processing calibration')
    metadata = json.loads((args.e3 / 'metadata.json').read_text())
    data = json.loads(args.dataset.read_text())
    cal = {r['id']: r for r in data['calibration']}
    measurements = prior(args.e3 / 'e3_1.jsonl')
    samples = {(mode, model): [(r['latency_ms']/1000, r['correct']) for r in measurements
                               if r['role'] == 'calibration' and r['model'] == model
                               and (cal[r['id']]['kind'] == 'recovery') == (mode == 'recovery')]
               for mode in ('normal', 'recovery') for model in MODELS}
    prof = core.profiles(samples)
    reference = statistics.mean(x[0] for m in ('normal', 'recovery') for x in samples[m, '0.6B'])
    gate = json.loads((args.e3 / 'e3_1.done').read_text())['recovery_gate']
    policies = POLICIES if gate else (*POLICIES, 'reserve_ungated')
    cases = {c['id']: c for c in data['evaluation']}
    results = []
    with ExitStack() as stack:
        capture = start_servers(args, output, metadata, stack)
        for k, seed in enumerate(SEEDS):
            trace = case_mix(data['evaluation'], 'W2', seed, reference / .7)[:64]
            assert len({row['kind'] for row in trace}) == 4
            for i, (condition, load) in enumerate(CONDITIONS.items()):
                turn = (k + i) % len(policies)
                for method in (*policies[turn:], *policies[:turn]):
                    stem = f'{condition}_{seed}_{method}'
                    summary = output / f'{stem}.json'
                    if summary.exists():
                        results.append(json.loads(summary.read_text()))
                        continue
                    result, llm = run_pair(args, capture, cases, trace, condition, method,
                                           max(unit / load, .0005) if load else None,
                                           output / f'{stem}_visual.jsonl', prof, gate, original, core)
                    (output / f'{stem}_llm.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in llm), encoding='utf-8')
                    record = dict(condition=condition, seed=seed, policy=method,
                                  nominal_vision_load=load, **result)
                    marker(summary, **record)
                    results.append(record)
                    print('E3.4', len(results), condition, method, flush=True)
    marker(output / 'campaign.done', rows=results, isolated_visual_job_s=unit,
           gpu_work='32 serial 1080p CUDA box-blur launches per foreground request', mode='separate process')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'e3', 'dataset', 'output', 'live-core'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    try:
        main(a)
    except Exception as exc:
        a.output.mkdir(parents=True, exist_ok=True)
        marker(a.output / 'campaign.failed', error=str(exc), finished=time.time())
        raise
