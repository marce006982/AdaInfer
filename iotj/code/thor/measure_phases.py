#!/usr/bin/env python3
"""Measure native llama.cpp timings, streamed TTFT, and FIFO blocking."""
import argparse
import json
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

MODELS = ('0.6B', '4B')
INPUTS = (128, 256, 512, 1024, 2048, 4096)
OUTPUTS = (8, 16, 32, 64, 128, 256)
SEED = 20261209
SYSTEM = 'You are an embodied agent. Choose exactly one next action from the list.'
BENCH_TEXT = (
    'The hallway sensor reports normal motion. A lamp beside the door is off. '
    'The previous command changed the fan speed. Two appliances have reported '
    'their status. The temperature is stable, and the window remains closed. '
) * 200


def call(port, route, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(f'http://127.0.0.1:{port}/{route}', data=data,
                  headers={'Content-Type': 'application/json'})
    return urlopen(req, timeout=120)


def get(port, route, payload=None):
    with call(port, route, payload) as response:
        return json.load(response)


def grade(output, case):
    final = re.findall(r'(?im)^\s*FINAL:\s*(\d+)\s*\.?\s*$', output)
    simple = re.fullmatch(r'\s*(\d+)\s*\.?\s*', output)
    if final or simple:
        return int(final[-1] if final else simple[1]) in case['accepted']
    annotated = re.findall(r'(?im)^\s*FINAL:\s*([1-6])\.\s*([^\r\n]+?)\s*$', output)
    if not annotated:
        return False
    index, text = annotated[-1]
    return (int(index) <= len(case['choices']) and int(index) in case['accepted']
            and case['choices'][int(index) - 1] == text.strip())


class Telemetry:
    def __init__(self, directory):
        self.samples = []
        if shutil.which('tegrastats'):
            cmd = ['tegrastats', '--interval', '100']
            self.kind = 'Jetson system RAM'
        elif shutil.which('nvidia-smi'):
            cmd = ['nvidia-smi', '--query-gpu=memory.used,temperature.gpu,power.draw',
                   '--format=csv,noheader,nounits', '-lms', '100']
            self.kind = 'total GPU memory'
        else:
            raise RuntimeError('No tegrastats or nvidia-smi available')
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                                        encoding='utf-8', errors='replace', bufsize=1)
        self.file = (directory / 'telemetry.jsonl').open('a', encoding='utf-8', buffering=1)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.process.stdout:
            tick = time.perf_counter()
            if self.kind == 'Jetson system RAM':
                memory = re.search(r'RAM\s+(\d+)/', line)
                if memory is None:
                    continue
                temps = [float(x) for x in re.findall(r'(?i)gpu(?:-thermal)?@([0-9.]+)C', line)]
                watts = re.search(r'\bVDD_IN\s+(\d+)mW', line)
                row = (tick, int(memory[1]), max(temps, default=None),
                       int(watts[1]) / 1000 if watts else None)
            else:
                fields = line.split(',')
                if len(fields) != 3 or not fields[0].strip().isdigit():
                    continue
                values = [float(x) if re.fullmatch(r'\s*\d+(?:\.\d+)?\s*', x) else None for x in fields]
                row = (tick, *values)
            self.samples.append(row)
            self.file.write(json.dumps(row) + '\n')

    def interval(self, start, end):
        samples = [s for s in self.samples if start <= s[0] <= end]
        # Short calls can finish within one sampling period. Preserve the nearest
        # observed sample separately and keep the in-interval peak missing.
        nearest = min(self.samples, key=lambda s: abs(s[0] - (start + end) / 2), default=None) if not samples else None
        return dict(memory_scope=self.kind, sample_count=len(samples),
                    peak_memory_mib=max((s[1] for s in samples), default=None),
                    nearest_memory_mib=nearest[1] if nearest else None,
                    nearest_sample_offset_s=nearest[0] - (start + end) / 2 if nearest else None,
                    gpu_temp_c=max((s[2] for s in samples if s[2] is not None), default=None),
                    mean_power_w=statistics.mean([s[3] for s in samples if s[3] is not None])
                    if any(s[3] is not None for s in samples) else None)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)
        self.thread.join(timeout=5)
        self.file.close()


class Capture:
    def __init__(self, args, telemetry, ports):
        self.args = args
        self.telemetry = telemetry
        self.ports = ports

    def tokens(self, model, text, special=False):
        return get(self.ports[model], 'tokenize', {'content': text, 'add_special': False,
                                                  'parse_special': special})['tokens']

    def infer(self, model, prompt, cap, fixed=False):
        config = {'prompt': prompt, 'n_predict': cap, 'temperature': 0, 'seed': SEED,
                  'stream': True, 'cache_prompt': False, 'ignore_eos': fixed}
        start = time.perf_counter()
        first = None
        content = []
        final = None
        with call(self.ports[model], 'completion', config) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                payload = line[6:].strip()
                if payload == b'[DONE]':
                    break
                event = json.loads(payload)
                if 'error' in event:
                    raise RuntimeError(event['error'])
                chunk = event.get('content') or ''
                if chunk:
                    first = first if first is not None else time.perf_counter()
                    content.append(chunk)
                if event.get('stop') is True:
                    final = event
        end = time.perf_counter()
        if final is None or 'timings' not in final:
            raise RuntimeError(f'Missing native final timings: {final!r}')
        t = final['timings']
        if t['prompt_n'] != len(prompt) or final.get('truncated') or (fixed and t['predicted_n'] != cap):
            raise RuntimeError(f'Unexpected token counts: input {len(prompt)}, cap {cap}, timings {t}, truncated {final.get("truncated")}')
        if t['prompt_ms'] <= 0 or t['predicted_ms'] <= 0:
            raise RuntimeError(f'Nonpositive stage time: {t}')
        return dict(model=model, input_tokens=t['prompt_n'], output_tokens=t['predicted_n'],
                    cap=cap, prefill_ms=t['prompt_ms'], decode_ms=t['predicted_ms'],
                    ttft_ms=(first - start) * 1000 if first is not None else None,
                    tpot_ms=((end - first) * 1000 / (t['predicted_n'] - 1))
                    if first is not None and t['predicted_n'] > 1 else None,
                    latency_ms=(end - start) * 1000, start=start, end=end,
                    stop_type=final.get('stop_type'), output=None if fixed else ''.join(content),
                    **self.telemetry.interval(start, end))

    def task(self, model, case):
        chat = (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n'
                f'<|im_start|>user\n{case["prompt"]}<|im_end|>\n'
                '<|im_start|>assistant\n<think>\n\n</think>\n\n')
        prompt = self.tokens(model, chat, special=True)
        if len(prompt) + 128 > 4608:
            raise ValueError(f'{case["id"]} exceeds useful context')
        row = self.infer(model, prompt, 128)
        row['correct'] = grade(row['output'], case)
        return row


def append(path, row):
    with path.open('a', encoding='utf-8') as file:
        file.write(json.dumps(row, ensure_ascii=False) + '\n')
        file.flush()
        os.fsync(file.fileno())


def prior(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def marker(path, **values):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(values, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def cases_from(directory):
    manifest = json.loads((directory / 'dataset_manifest.json').read_text(encoding='utf-8'))
    sets = {}
    for role in ('calibration', 'evaluation'):
        content = (directory / f'{role}.json').read_bytes()
        if sha256(content).hexdigest() != manifest[role]['cases_sha256']:
            raise ValueError(f'{role} checksum mismatch')
        cases = json.loads(content)
        if len(cases) != manifest[role]['states']:
            raise ValueError(f'{role} size mismatch')
        sets[role] = cases
    left, right = ({x['group'] for x in sets[role]} for role in sets)
    if left & right:
        raise ValueError('Calibration/evaluation group overlap')
    return sets


def characterize(capture, cases, quick=False):
    directory = capture.args.output
    path = directory / 'e1_1.jsonl'
    completed = {(r['role'], r['id'], r['model'], r['replicate']) for r in prior(path)}
    for repeat in range(1 if quick else 5):
        rng = random.Random(SEED + repeat)
        order = []
        for role, rows in cases.items():
            selected = rows[:6] if quick else rows
            for case in selected:
                order.extend((role, case, model) for model in MODELS)
        rng.shuffle(order)
        for role, case, model in order:
            key = (role, case['id'], model, repeat)
            if key in completed:
                continue
            row = capture.task(model, case)
            append(path, dict(role=role, id=case['id'], group=case['group'], mode=case['mode'],
                              replicate=repeat, **row))
            completed.add(key)
            if len(completed) % 20 == 0 or len(completed) <= 2:
                print('E1.1', len(completed), flush=True)
    expected = 10 * sum(len(rows) for rows in cases.values())
    if not quick:
        if len(completed) != expected or len(prior(path)) != expected:
            raise RuntimeError('E1.1 row count or uniqueness mismatch')
        marker(directory / 'e1_1.done', rows=expected, finished=time.time())


def sweep(capture, prompts):
    directory = capture.args.output
    path = directory / 'e1_2.jsonl'
    completed = {(r['model'], r['input_tokens'], r['cap'], r['replicate']) for r in prior(path)}
    for repeat in range(5):
        order = [(model, length, cap) for model in MODELS for length in INPUTS for cap in OUTPUTS]
        random.Random(SEED + repeat).shuffle(order)
        for model, length, cap in order:
            key = (model, length, cap, repeat)
            if key in completed:
                continue
            row = capture.infer(model, prompts[model][:length], cap, fixed=True)
            append(path, dict(replicate=repeat, **row))
            completed.add(key)
            if len(completed) % 12 == 0 or len(completed) <= 2:
                print('E1.2', len(completed), flush=True)
    expected = len(MODELS) * len(INPUTS) * len(OUTPUTS) * 5
    if len(completed) != expected or len(prior(path)) != expected:
        raise RuntimeError('E1.2 row count or uniqueness mismatch')
    marker(directory / 'e1_2.done', rows=expected, finished=time.time())


def blocking(capture, prompts):
    directory = capture.args.output
    rows = prior(directory / 'e1_2.jsonl')
    profile = {}
    for model in MODELS:
        for length in INPUTS:
            for cap in OUTPUTS:
                selected = [r for r in rows if (r['model'], r['input_tokens'], r['cap']) == (model, length, cap)]
                profile[model, length, cap] = {key: statistics.median(r[key] for r in selected)
                                               for key in ('prefill_ms', 'decode_ms', 'latency_ms')}
    # Match two contrasting shapes by total isolated service cost, before running pairs.
    candidates = []
    for a in [(4096, 8), (4096, 16), (4096, 32), (2048, 8), (2048, 16)]:
        for b in [(128, 16), (128, 32), (128, 64), (128, 128), (256, 32), (256, 64)]:
            x, y = (profile[('4B',) + shape] for shape in (a, b))
            gap = abs(x['latency_ms'] - y['latency_ms']) / max(x['latency_ms'], y['latency_ms'])
            fraction = abs(x['prefill_ms'] / (x['prefill_ms'] + x['decode_ms'])
                           - y['prefill_ms'] / (y['prefill_ms'] + y['decode_ms']))
            candidates.append((gap, -fraction, a, b))
    gap, negative_fraction, shape_a, shape_b = min(candidates)
    shapes = sorted({(128, 8), (4096, 8), (128, 256), (4096, 256), shape_a, shape_b})
    marker(directory / 'e1_3_design.json', matched_shapes=[shape_a, shape_b],
           isolated_cost_gap=gap, prefill_share_difference=-negative_fraction,
           routine_shape=[256, 16], deadlines_ms=[500, 1500], repetitions=5)
    path = directory / 'e1_3.jsonl'
    completed = {(r['length'], r['cap'], r['arrival_level'], r['replicate']) for r in prior(path)}
    small = profile['0.6B', 256, 16]['latency_ms']
    for repeat in range(5):
        orders = [(shape, level) for shape in shapes for level in ('early', 'decode', 'late')]
        random.Random(SEED + repeat).shuffle(orders)
        for (length, cap), level in orders:
            key = (length, cap, level, repeat)
            if key in completed:
                continue
            large = profile['4B', length, cap]
            offset = {'early': max(.1, large['prefill_ms'] * .35),
                      'decode': large['prefill_ms'] + large['decode_ms'] * .4,
                      'late': large['latency_ms'] * 1.12}[level]
            origin = time.perf_counter()
            with ThreadPoolExecutor(max_workers=1) as pool:
                def arrive():
                    time.sleep(max(0, origin + offset / 1000 - time.perf_counter()))
                    return time.perf_counter()
                future = pool.submit(arrive)
                recovery = capture.infer('4B', prompts['4B'][:length], cap, fixed=True)
                arrival = future.result()
                routine = capture.infer('0.6B', prompts['0.6B'][:256], 16, fixed=True)
            relative = (arrival - recovery['start']) * 1000
            wait = (routine['start'] - arrival) * 1000
            response = (routine['end'] - arrival) * 1000
            prediction = max(0, large['latency_ms'] - max(0, relative)) + small
            measured_phase = ('before_dispatch' if relative < 0 else 'after_completion'
                              if arrival >= recovery['end'] else 'before_first_token'
                              if recovery['ttft_ms'] is not None and relative < recovery['ttft_ms'] else 'after_first_token')
            append(path, dict(length=length, cap=cap, arrival_level=level, replicate=repeat,
                              target_offset_ms=offset, relative_arrival_ms=relative,
                              observed_client_phase=measured_phase, waiting_ms=wait,
                              routine_response_ms=response, predicted_response_ms=prediction,
                              recovery=recovery, routine=routine, **{
                                  f'miss_{d}ms': response > d for d in (500, 1500)}))
            completed.add(key)
            if len(completed) % 10 == 0 or len(completed) == 1:
                print('E1.3', len(completed), flush=True)
    if len(completed) != len(shapes) * 15 or len(prior(path)) != len(completed):
        raise RuntimeError('E1.3 row count or uniqueness mismatch')
    marker(directory / 'e1_3.done', rows=len(completed), finished=time.time())


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    binary = str(args.binary.resolve(strict=True))
    weights = dict(zip(MODELS, (args.small.resolve(strict=True), args.large.resolve(strict=True))))
    ports = dict(zip(MODELS, (args.port, args.port + 1)))
    for port in ports.values():
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
    cases = cases_from(args.inputs)
    metadata = dict(device=args.device, binary=binary, weights={k: str(v) for k, v in weights.items()},
                    seed=SEED, concurrency=1, native_no_thinking_prefix=True,
                    dataset_manifest=json.loads((args.inputs / 'dataset_manifest.json').read_text(encoding='utf-8')), commands={})
    for name, command in [('version', [binary, '--version']), ('gpu', ['nvidia-smi', '-L']),
                          ('power_mode', ['nvpmodel', '-q'])]:
        if shutil.which(command[0]):
            result = subprocess.run(command, capture_output=True, text=True, timeout=20,
                                    encoding='utf-8', errors='replace')
            metadata[name] = (result.stdout + result.stderr).strip()
    with ExitStack() as stack:
        telemetry = Telemetry(args.output)
        stack.callback(telemetry.close)
        capture = Capture(args, telemetry, ports)
        servers = []
        for model in MODELS:
            command = [binary, '-m', str(weights[model]), '--host', '127.0.0.1',
                       '--port', str(ports[model]), '--ctx-size', '4608', '--parallel', '1',
                       '--n-gpu-layers', '99', '--device', 'CUDA0', '--verbosity', '4', '--threads', '4', '--batch-size', '512',
                       '--ubatch-size', '512', '--no-context-shift', '--cache-ram', '0']
            metadata['commands'][model] = command
            logfile = stack.enter_context((args.output / f'server_{model}.log').open('a', encoding='utf-8'))
            server = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT)
            stack.callback(stop, server)
            servers.append(server)
            for attempt in range(240):
                if server.poll() is not None:
                    raise RuntimeError(f'{model} failed to start; see server log')
                try:
                    if get(ports[model], 'health').get('status') == 'ok':
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise RuntimeError(f'{model} startup timeout')
        marker(args.output / 'metadata.json', **metadata)
        prompts = {model: capture.tokens(model, BENCH_TEXT) for model in MODELS}
        if len(prompts[MODELS[0]]) < max(INPUTS) or prompts[MODELS[0]] != prompts[MODELS[1]]:
            raise RuntimeError('Incompatible tokenizers or insufficient microbenchmark source length')
        for model in MODELS:
            for _ in range(2):
                row = capture.infer(model, prompts[model][:128], 8, fixed=True)
            logs = (args.output / f'server_{model}.log').read_text(errors='replace')
            if not re.search(r'offloaded\s+(\d+)/\1 layers to GPU', logs):
                raise RuntimeError(f'{model} full offload missing; see server log')
            print('WARM', model, {k: row[k] for k in ('prefill_ms', 'decode_ms', 'latency_ms')}, flush=True)
        characterize(capture, cases, quick=True)
        if not args.pilot:
            sweep(capture, prompts)
            blocking(capture, prompts)
            characterize(capture, cases)
            marker(args.output / 'campaign.done', device=args.device, finished=time.time())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('binary', 'small', 'large', 'inputs', 'output'):
        parser.add_argument(f'--{arg}', required=True, type=Path)
    parser.add_argument('--device', required=True)
    parser.add_argument('--port', default=18291, type=int)
    parser.add_argument('--pilot', action='store_true')
    parsed = parser.parse_args()
    try:
        main(parsed)
    except Exception as exc:
        if parsed.output.exists():
            marker(parsed.output / 'campaign.failed', error=str(exc), finished=time.time())
        raise
