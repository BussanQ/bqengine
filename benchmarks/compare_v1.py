#!/usr/bin/env python3
"""Offline Qwen4 / Inkling comparison of bq_engine::Engine and stock Splash 1.9.3.

Build: cargo build --locked --release -p bq-engine --example bench_ids
Also build the tokenization CLI with cargo build --locked --release -p bq-cli.
A block starts fresh model processes in turn. Each cold wave uses one new salt
per lane. A hot wave immediately reuses the preceding wave's salts.
Use --baseline-host PATH to compare two builds of bench_ids without Splash.
"""

import argparse
import json
import math
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import compare as base
from compare import require

CASES = {
    'code': ('code', 512, 64, 0.0, 42),
    'write': ('code', 512, 256, 0.0, 42),
    'zh': ('zh', 512, 64, 0.65, 71),
    'long': ('code', 8192, 64, 0.0, 42),
    'notes': ('en-notes', 32768, 64, 0.0, 42),
    'math': ('math', 131072, 64, 0.0, 42),
}


def read(p):
    line = p.stdout.readline()
    require(line, f'engine pipe closed ({p.poll()})')
    return json.loads(line)


def bq_wave(p, a, ids, salts):
    jobs = [
        {
            'ids': ids,
            'max_tokens': a.generate,
            'salt': salt,
            'sampling': {'seed': a.seed, 'temperature': a.temperature},
        }
        for salt in salts
    ]
    data = (json.dumps(jobs, separators=(',', ':')) + '\n').encode()
    first = [None] * len(jobs)
    token_ids = [[] for _ in jobs]
    parts = [[] for _ in jobs]
    results = [None] * len(jobs)
    pending = len(jobs)
    start = time.perf_counter()
    p.stdin.write(data)
    p.stdin.flush()
    while pending:
        packet = read(p)
        i, e = packet['index'], packet['event']
        require(0 <= i < len(jobs) and not results[i], 'unexpected stream index')
        if e['type'] == 'delta':
            if e['text']:
                first[i] = first[i] or time.perf_counter()
                parts[i].append(e['text'])
            token_ids[i].extend(e['ids'])
        elif e['type'] == 'done':
            end = time.perf_counter()
            pending -= 1
            u, m = e['usage'], e['metrics']
            require(
                e['reason'] in ('stop', 'length') and u['output_tokens'] == len(token_ids[i]),
                'BQEngine confirmed count mismatch',
            )
            results[i] = base.measurements(
                start,
                first[i],
                end,
                ''.join(parts[i]).encode(),
                u['input_tokens'],
                u['cached_tokens'],
                u['output_tokens'],
                'memory' if u['cached_tokens'] else 'miss',
                dict(m, cycles=m['verification_cycles'], drafted_tokens=m['draft_tokens']),
            )
            results[i]['confirmed_ids'] = token_ids[i]
        else:
            require(e['type'] == 'start', 'unexpected engine event')
    return results, (end - start) * 1000


def splash_wave(pool, port, a, ids, salts):
    # Launch one independent HTTP client per lane. Batch elapsed includes
    # client skew and the drain of the last response, not the thread startup.
    starts, ends = [], []
    barrier = threading.Barrier(len(salts), timeout=15)

    def task(salt):
        barrier.wait()
        starts.append(time.perf_counter())
        result = base.splash_request(a, port, ids, salt)
        ends.append(time.perf_counter())
        return result

    results = list(pool.map(task, salts))
    return results, (max(ends) - min(starts)) * 1000


def check_splash(a, info):
    plan = info['memory_plan']
    model, budget = plan['model'], plan['budget']
    cache = info['identity']['cache']
    require(plan['valid'] and Path(model['model_name']).samefile(a.model), 'wrong Splash model')
    require(
        info['maximum_context_tokens'] == a.context and info['verify_rows'] == a.rows,
        'wrong context or verification settings',
    )
    require(
        budget['configured_memory_limit_bytes']
        == info['memory_governor']['limit_bytes']
        == a.memory << 20,
        'wrong Splash memory budget',
    )
    require(
        cache['activations'] == 'bf16'
        and cache['cached_states'] == ('none' if base.inkling(a) else 'exact')
        and model['kv_format'] == 'bf16'
        and model['state_format'] == 'fp32',
        'precision mismatch',
    )
    require(
        budget['draft_weights_bytes'] > 0 and budget['maximum_batch_width'] == a.lanes,
        'draft or width mismatch',
    )
    require(not info['disk']['limit_bytes'], 'unexpected disk cache')
    table = info['streamed_table']
    if base.inkling(a):
        require(
            table is None
            and model['attention_layers'] == 48
            and model['kv_heads'] == 8
            and model['head_dimension'] == 128,
            'wrong Inkling layout',
        )
    else:
        require((32 << 20) - 512 < table['cache_bytes'] <= 32 << 20, 'PLE mismatch')
    return {
        'context': a.context,
        'lanes': a.lanes,
        'concurrency': budget['concurrent_requests'],
        'cache': cache,
        'memory_bytes': info['memory_actual']['current_bytes'],
        'peak_memory_bytes': info['memory_actual']['peak_bytes'],
        'draft_weights_bytes': budget['draft_weights_bytes'],
        'thermal': info['thermal_state'],
        'decode_batches_by_width': info['scheduler']['decode_batches_by_width'],
        'reused_tokens': info['cache']['reused_tokens'],
        'deduplicated_kv_tokens': info['cache']['deduplicated_kv_tokens'],
    }


def check_bq(a, info):
    require(
        info['family'] == a.family and info['context'] == a.context and info['lanes'] == a.lanes,
        'wrong BQEngine model, context or lanes',
    )
    require(
        info['memory_budget'] == a.memory << 20
        and info['cache_disk_bytes'] == 0
        and not (info['failed'] or info['cancelled'] or info['timeouts']),
        'BQEngine runtime mismatch',
    )
    return info


@contextmanager
def process(a, name):
    bq = name in ('bq', 'baseline')
    if bq:
        host = a.host if name == 'bq' else a.baseline_host
        cmd = [host, a.model, a.draft, str(a.context), str(a.memory), str(a.lanes), a.rows]
        if base.inkling(a):
            cmd.append('--no-ple')
    else:
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        cmd = [
            'splash',
            'serve',
            '--model',
            a.repo,
            '--model-dir',
            a.model,
            '--draft-model',
            a.draft,
            '--offline',
            '--host',
            '127.0.0.1',
            '--port',
            str(port),
            '--language-only',
            '--no-webui',
            '--max-concurrent-requests',
            str(a.lanes),
            '--max-memory',
            f'{a.memory}M',
            '--max-context',
            str(a.context),
            '--verify-rows',
            a.rows,
            '--weights',
            'original',
            '--activations',
            'bf16',
            '--kv-format',
            'bf16',
            '--cached-states',
            'exact',
            '--request-timeout',
            '2h',
            '--reasoning-effort',
            'off',
            '--max-cache-disk',
            '0',
        ]
        if not base.inkling(a):
            cmd.extend(['--state-format', 'fp32', '--ple-memory', '32M', '--ple-file-cache', 'auto'])
    with tempfile.TemporaryFile() as log, ThreadPoolExecutor(max_workers=a.lanes) as pool:
        started = time.perf_counter()
        p = sp.Popen(cmd, stdin=sp.PIPE if bq else sp.DEVNULL, stdout=sp.PIPE if bq else log, stderr=log)
        try:
            if bq:
                ready = check_bq(a, read(p)['ready'])

                def wave(scenario, ids, salts):
                    return bq_wave(p, scenario, ids, salts)

                def status():
                    p.stdin.write(b'[]\n')
                    p.stdin.flush()
                    return check_bq(a, read(p)['status'])
            else:
                ready = check_splash(a, base.wait_ready(p, port))

                def wave(scenario, ids, salts):
                    return splash_wave(pool, port, scenario, ids, salts)

                def status():
                    return check_splash(a, base.status(port))

            ready['load_s'] = time.perf_counter() - started
            print(f'{name} ready in {ready["load_s"]:.2f}s', flush=True)
            yield wave, ready, lambda: dict(status(), process_peaks=base.process_peaks(p.pid))
        except BaseException:
            log.seek(max(0, log.tell() - 3200))
            print(log.read().decode(errors='replace'), file=sys.stderr, flush=True)
            raise
        finally:
            if bq:
                p.stdin.close()
            elif p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=45)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
                raise
            if bq:
                p.stdout.close()
        require(p.returncode == 0, f'{name} stopped with {p.returncode}')


def stats(items):
    return {
        'median': statistics.median(items),
        'p95': sorted(items)[math.ceil(0.95 * len(items)) - 1],
        'sd': statistics.stdev(items) if len(items) > 1 else None,
    }


def summary(records, other='splash'):
    result = {}
    for case in sorted({r['scenario'] for r in records}):
        group = result[case] = {}
        signatures = {}
        for name in ('bq', other):
            waves = [
                r for r in records if r['scenario'] == case and r['name'] == name and r['round'] >= 0
            ]
            rows = [lane for w in waves for lane in w['lanes']]
            signatures[name] = {
                (w['round'], i): x['text_sha256'] for w in waves for i, x in enumerate(w['lanes'])
            }
            metrics = group[name] = {
                k: stats([x[k] for x in rows])
                for k in ('ttft_ms', 'decode_tok_s', 'total_ms', 'prefill_tok_s', 'cached', 'output')
            }
            metrics['aggregate_tok_s'] = stats([w['aggregate_tok_s'] for w in waves])
            metrics['wave_ms'] = stats([w['wave_ms'] for w in waves])
            metrics['cycles'] = stats([x['engine']['cycles'] for x in rows])
            metrics['ms_per_cycle'] = stats(
                [(x['total_ms'] - x['ttft_ms']) / x['engine']['cycles'] for x in rows]
            )
            metrics['accepted_per_cycle'] = sum(
                x['engine']['accepted_draft_tokens'] for x in rows
            ) / sum(x['engine']['cycles'] for x in rows)
            metrics['acceptance'] = sum(x['engine']['accepted_draft_tokens'] for x in rows) / sum(
                x['engine']['drafted_tokens'] for x in rows
            )
        require(signatures['bq'].keys() == signatures[other].keys(), 'unpaired samples')
        group['same_text'] = sum(v == signatures[other][k] for k, v in signatures['bq'].items())
        group['pairs'] = len(signatures['bq'])
        if other == 'baseline':
            # Keep token-by-token parity distinct from rendered text. Special
            # tokens or tokenizer normalization can hide a different sequence.
            ids = {
                (w['name'], w['round'], i): x['confirmed_ids']
                for w in records
                if w['scenario'] == case and w['round'] >= 0
                for i, x in enumerate(w['lanes'])
            }
            group['same_ids'] = sum(
                ids['bq', n, i] == ids[other, n, i] for n, i in signatures['bq']
            )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--draft', type=Path, required=True)
    cli.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    cli.add_argument('--host', type=Path, default=Path('target/release/examples/bench_ids'))
    cli.add_argument('--baseline-host', type=Path, help='compare against another bench_ids build')
    cli.add_argument('--rows', choices=['auto', 'all'], default='auto')
    cli.add_argument('--lanes', type=int, default=1)
    cli.add_argument('--context', type=int, default=9216)
    cli.add_argument('--memory', type=int, default=27648)
    cli.add_argument('--cases', nargs='+', choices=CASES, default=['code', 'write', 'zh'])
    cli.add_argument('--hot', action='store_true', help='repeat code wave for immediate RAM reuse')
    cli.add_argument('--first', choices=['bq', 'splash', 'baseline'], default='bq')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    a = cli.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.repo = None
    base.configure_model(a)
    require(len(a.cases) == len(set(a.cases)) and (not a.hot or 'code' in a.cases), 'invalid scenarios')
    require(1 <= a.lanes <= 64, 'invalid lane count')
    other = 'baseline' if a.baseline_host else 'splash'
    require(a.first in ('bq', other), 'first engine does not match comparison')
    if a.baseline_host:
        version = 'bench_ids'
        require(not a.host.samefile(a.baseline_host), 'expected two different executables')
    else:
        version = sp.check_output(['splash', '--version'], text=True).strip()
        require(version == 'Splash 1.9.3', 'unexpected Splash version')
    warm, per, blocks = (0, 1, 1) if a.smoke else (3, 5, 2)
    jobs = {}
    prompts = {}
    for key in a.cases:
        case, tokens, generate, temp, seed = CASES[key]
        require(tokens + generate <= a.context, 'context too short')
        jobs[key] = SimpleNamespace(
            case=case,
            tokens=tokens,
            generate=generate,
            temperature=temp,
            seed=seed,
            bin=a.bin,
            model=a.model,
            repo=a.repo,
        )
        prompts[key] = base.inputs(jobs[key])
    prime = SimpleNamespace(generate=16, temperature=0.0, seed=42, repo=a.repo)
    files = base.model_files(a.model, a.draft)
    tracked = files + [a.host, a.bin]
    if a.baseline_host:
        tracked.append(a.baseline_host)
    ident = [base.identity(p) for p in tracked]
    records = []
    with a.out.open('x') as out:

        def emit(obj):
            print(json.dumps(obj, ensure_ascii=False), file=out, flush=True)

        cfg = {
            'utc': datetime.now(timezone.utc).isoformat(),
            'machine': base.machine(),
            'version': version,
            'cli_version': sp.check_output([a.bin, '--version'], text=True).strip(),
            'host_hash': base.digest(a.host.read_bytes()),
            'model': a.model.name,
            'repo': a.repo,
            'rows': a.rows,
            'context': a.context,
            'lanes': a.lanes,
            'memory_mib': a.memory,
            'kv': 'bf16',
            'activations': 'bf16',
            'state': 'fp32',
            'cached_states': 'none' if base.inkling(a) else 'exact',
            'ple_mib': 0 if base.inkling(a) else 32,
            'ple_file_cache': None if base.inkling(a) else 'auto',
            'ssd_mib': 0,
            'cases': {k: CASES[k] for k in a.cases},
            'ids': prompts,
            'hot': a.hot,
            'first': a.first,
            'blocks': blocks,
            'warmups_per_block': warm,
            'measurements_per_block': per,
            'files': base.manifest(files, not a.smoke),
        }
        if a.baseline_host:
            cfg['baseline_hash'] = base.digest(a.baseline_host.read_bytes())
        emit({'config': cfg})
        order = [a.first, other if a.first == 'bq' else 'bq']
        run_id = uuid.uuid4().hex
        for b in range(blocks):
            for name in order:
                with process(a, name) as (request, ready, status):
                    emit({'start': name, 'block': b, 'ready': ready})
                    request(prime, base.short_prompt(a), [f'{run_id}-prime'])
                    for i in range(-warm, per):
                        for key, scenario in jobs.items():
                            salts = [f'{run_id}-{b}-{i}-{key}-{j}' for j in range(a.lanes)]
                            for hot in range(2 if a.hot and key == 'code' else 1):
                                rows, wall = request(scenario, prompts[key], salts)
                                label = key + ('-hot' if hot else '')
                                for lane, x in enumerate(rows):
                                    sample = f'{name} block {b} round {i} {label} lane {lane}'
                                    require(
                                        x['prompt'] == scenario.tokens
                                        and x['output'] == scenario.generate,
                                        f'{sample}: wrong token budget {x["prompt"]} / {x["output"]}',
                                    )
                                    require(
                                        bool(x['cached']) == bool(hot),
                                        f'{sample}: unexpected cached tokens {x["cached"]}',
                                    )
                                    require(x['engine']['cycles'] > 0, f'{sample}: inactive draft')
                                r = {
                                    'block': b,
                                    'round': i if i < 0 else b * per + i,
                                    'name': name,
                                    'scenario': label,
                                    'lanes': rows,
                                    'wave_ms': wall,
                                    'aggregate_tok_s': 1000 * sum(x['output'] for x in rows) / wall,
                                }
                                emit(r)
                                records.append(r)
                                print(
                                    f'{b} {name} {i:2} {r["scenario"]:8} {wall:8.1f}ms '
                                    f'first {rows[0]["ttft_ms"]:7.1f} decode {rows[0]["decode_tok_s"]:6.1f} '
                                    f'aggregate {r["aggregate_tok_s"]:6.1f} tok/s',
                                    flush=True,
                                )
                    emit({'stop': name, 'block': b, 'status': status()})
                require(ident == [base.identity(p) for p in tracked], 'binary or model changed')
            order.reverse()
        report = summary(records, other)
        emit({'summary': report})
        metric = 'decode_tok_s' if a.lanes == 1 else 'aggregate_tok_s'
        for key, g in report.items():
            parity = f'{g["same_text"]}/{g["pairs"]} equal texts'
            if 'same_ids' in g:
                parity += f', {g["same_ids"]}/{g["pairs"]} equal token sequences'
            rates = (f'{k} {g[k][metric]["median"]:.2f}' for k in ('bq', other))
            print(key, parity, metric, *rates)


if __name__ == '__main__':
    main()
