#!/usr/bin/env python3
"""Freeze HomeBench-derived cases and executable virtual recovery cases by home."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

HOME_BENCH_COMMIT = '6d650caa19ba061e8790fc0f78f506169d029e4e'
SEED = 20261209
DEADLINES = {'routine': 1.5, 'query': 2.0, 'composite': 3.0, 'recovery': 4.0}
FUNC = re.compile(r'[a-z0-9_]+\.[a-z0-9_]+\.[a-z0-9_]+\([^()]*\)')
SYSTEM = ('You control a virtual smart home. Use only the supplied controls and state. '
          'Output only the requested machine response between braces. '
          'Example: {study_room.light.turn_off()}')


def read_jsonl(path):
    with path.open(encoding='utf-8') as file:
        return [json.loads(line) for line in file]


def commands(text):
    compact = re.sub(r'\s+', '', text.strip().strip("'{}"))
    return [x for x in compact.split(',') if x]


def choose_valid(case, home):
    # Room selection depends only on the public instruction. The reference is
    # used to validate existing labels, never to select the given capabilities.
    instruction = case['input'].lower().replace(' ', '_')
    rooms = {room for room in home['home_status'] if room in instruction}
    capabilities = [m for m in home['method'] if m['room_name'] in rooms]
    allowed = {f'{m["room_name"]}.{m["device_name"]}.{m["operation"]}' for m in capabilities}
    reference = commands(case['output'])
    state = {k: v for k, v in home['home_status'].items() if k in rooms}
    if not rooms or not reference or not all(FUNC.fullmatch(x) and x.split('(')[0] in allowed for x in reference):
        return None
    options = ' '.join(f'{m["room_name"]}.{m["device_name"]}.{m["operation"]}('
                       + ','.join(p['name'] for p in m['parameters']) + ')' for m in capabilities)
    prompt = (f'State: {json.dumps(state, separators=(",", ":"))}\n'
              f'Available controls: {options}\nUser instruction: {case["input"]}\n'
              'Use comma-separated function calls. If a requested action is impossible use error_input for it.')
    kind = 'routine' if case['type'] == 'normal' else 'composite'
    return dict(id=case['id'], home_id=case['home_id'], kind=kind,
                source='HomeBench valid instruction', prompt=prompt,
                expected=reference, allowed=sorted(allowed), cap=64 if kind == 'routine' else 128)


def query(home, rng):
    options = []
    for room, state in home['home_status'].items():
        for name, device in state.items():
            if not isinstance(device, dict) or 'state' not in device:
                continue
            options.append((room, name, 'state', device['state']))
            for attribute, detail in device.get('attributes', {}).items():
                if isinstance(detail, dict) and isinstance(detail.get('value'), (int, str)):
                    options.append((room, name, attribute, detail['value']))
    room, name, attribute, value = rng.choice(options)
    state = json.dumps(home['home_status'][room], separators=(',', ':'))
    prompt = (f'Telemetry for {room}: {state}\n'
              f'Report {attribute} of {room}.{name}. Output one {{value}}. Do not issue any control command.')
    return dict(id=f'query_{home["home_id"]}', home_id=home['home_id'], kind='query',
                source='query derived from HomeBench state', prompt=prompt,
                expected=[str(value).lower()], allowed=[], cap=32)


def recovery(home, variant, rng):
    supported = {'light': 'lighting', 'air_conditioner': 'cooling', 'heater': 'heating',
                 'humidifier': 'humidifying', 'air_purifiers': 'air_filtering'}
    candidates = [(room, name, supported[name]) for room, state in home['home_status'].items()
                  for name in state if name in supported]
    room, device, goal = rng.choice(candidates)
    alternate_room = rng.choice(sorted(r for r in home['home_status'] if r != room))
    base = f'{room}.{device}'
    def path(site, unit, available, permitted, watts, battery):
        return dict(control=f'{site}.{unit}.turn_on()', room=site, available=available,
                    permitted=permitted, rated_w=watts, battery_pct=battery)
    # In every variant the primary has just failed. Options vary in locality,
    # access rights, availability or backup capacity, with no fixed answer index.
    draw = rng.sample(range(21, 66), 6)
    routes = [path(room, 'main_' + device, False, True, draw[0], 90),
              path(room, 'relay_' + device, True, True, draw[1], 48),
              path(room, 'aux_' + device, True, variant != 0, draw[2], 75),
              path(room, 'portable_' + device, variant != 1, True, draw[3], 31),
              path(alternate_room, 'spare_' + device, True, True, draw[4], 83),
              path(room, 'reserve_' + device, True, True, draw[5], 18)]
    power_max, battery_min = ((55, 30), (70, 35), (70, 60))[variant]
    # Ensure the injected state contains at least one permitted local fallback.
    # This condition is part of workload generation, not a model-based filter.
    if variant == 0:
        routes[1]['rated_w'] = min(routes[1]['rated_w'], power_max)
    valid = [r for r in routes if r['room'] == room and r['available'] and r['permitted']
             and r['rated_w'] <= power_max and r['battery_pct'] >= battery_min]
    expected = min(valid, key=lambda r: r['rated_w'])['control']
    rng.shuffle(routes)
    journal = [{'attempt': base + '.turn_on()', 'result': 'device_unavailable', 'time_s': -3},
               {'attempt': 'refresh topology', 'result': 'completed', 'time_s': -1}]
    prompt = (f'Goal: restore {goal} in {room}.\nPrevious events: {json.dumps(journal)}\n'
              f'Choose exactly one control in {room} with available=true and permitted=true, '
              f'battery_pct at least {battery_min} and rated_w at most {power_max}. '
              'Among feasible controls choose the lowest rated_w.\n'
              f'Current routes: {json.dumps(routes, separators=(",", ":"))}\n'
              'Reply with the one control string enclosed in braces.')
    return dict(id=f'fault_{home["home_id"]}_{variant}', home_id=home['home_id'], kind='recovery',
                source='injected virtual failure, HomeBench room topology', prompt=prompt,
                expected=[expected], allowed=[r['control'].split('(')[0] for r in routes],
                cap=64, execution=dict(routes=routes, room=room, power_max=power_max,
                                       battery_min=battery_min))


def score(output, case):
    match = re.fullmatch(r'\s*\{([^{}]+)\}\s*', output, re.DOTALL)
    if not match:
        return False
    if case['kind'] == 'query':
        return match[1].strip().lower() == case['expected'][0]
    parsed = commands(match[1])
    if any(not FUNC.fullmatch(s) or s.split('(')[0] not in case['allowed'] for s in parsed):
        return False
    if case['kind'] == 'recovery':
        state = case['execution']
        if len(parsed) != 1:
            return False
        routes = {r['control']: r for r in state['routes']}
        route = routes.get(parsed[0])
        return bool(route and route['available'] and route['permitted'] and route['room'] == state['room']
                    and route['battery_pct'] >= state['battery_min'] and route['rated_w'] <= state['power_max']
                    and parsed == case['expected'])
    return Counter(parsed) == Counter(case['expected'])


def main(source, output):
    homes = {r['home_id']: r for r in read_jsonl(source / 'home_status_method.jsonl')}
    chosen_homes = set()
    collections = {}
    rng = random.Random(SEED)
    for role, stem, size in [('calibration', 'valid', 16), ('evaluation', 'test', 32)]:
        grouped = defaultdict(lambda: defaultdict(list))
        for upstream in read_jsonl(source / f'{stem}_data.jsonl'):
            if upstream['type'] != 'normal' and not re.fullmatch(r'multi[2-4]_normal', upstream['type']):
                continue
            prepared = choose_valid(upstream, homes[upstream['home_id']])
            if prepared:
                grouped[prepared['home_id']][prepared['kind']].append(prepared)
        selected = [key for key, rows in sorted(grouped.items()) if key not in chosen_homes
                    and rows['routine'] and rows['composite']]
        if len(selected) < size:
            raise ValueError(f'Only {len(selected)} homes have eligible {role} records')
        rng.shuffle(selected)
        cases = []
        for home_id in selected[:size]:
            home = homes[home_id]
            rows = grouped[home_id]
            cases.extend(rng.choice(rows[kind]) for kind in ('routine', 'composite'))
            cases.append(query(home, rng))
            cases.extend(recovery(home, variant, rng) for variant in range(3))
        for case in cases:
            case['deadline_s'] = DEADLINES[case['kind']]
            assert score('{' + ','.join(case['expected']) + '}', case)
            assert not score('{error_input}', case)
        chosen_homes.update(selected[:size])
        collections[role] = cases
    datasets = {role: dict(count=len(cases), homes=sorted({c['home_id'] for c in cases}),
                           categories=Counter(c['kind'] for c in cases)) for role, cases in collections.items()}
    payload = dict(benchmark_commit=HOME_BENCH_COMMIT, seed=SEED, manifest=datasets, **collections)
    data = json.dumps(payload, separators=(',', ':'), ensure_ascii=True) + '\n'
    output.write_text(data, encoding='utf-8')
    print(json.dumps(datasets, indent=2))
    print('SHA256', sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    main(a.source, a.output)
