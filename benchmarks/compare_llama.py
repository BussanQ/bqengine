#!/usr/bin/env python3
"""Run stock llama.cpp on the exact Qwen4 prompts recorded by compare_v1.py."""

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess as sp
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import compare as base
from compare import require
from compare_v1 import CASES, stats
from report_v1 import verify

BUILD = 'b13368-7b923e60a'
CONTEXT = 9216
PRESETS = {
    'bf16-1': (1, 'bf16', ('code', 'code-hot')),
    'f16-1': (1, 'f16', ('code', 'code-hot', 'write', 'zh', 'long')),
    'f16-4': (4, 'f16', ('code', 'code-hot')),
}


def read_inputs(root, lanes, scenarios):
    required = {k.removesuffix('-hot') for k in scenarios}
    names = ['auto-4'] if lanes == 4 else ['all-1', 'auto-1']
    ids = {}
    refs = {}
    for name in names:
        path = root / (name + '.jsonl')
        c, _, _ = verify(path)
        require(c['lanes'] == lanes and c['context'] == CONTEXT, 'unexpected reference shape')
        require(c['machine'] == base.machine(), 'reference machine differs')
        for key in required.intersection(c['ids']):
            require(ids.setdefault(key, c['ids'][key]) == c['ids'][key], 'reference tokens differ')
        refs[name] = base.digest(path.read_bytes())
        if len(refs) == 1:
            files = c['files'][:-2]
        require(c['files'][:-2] == files, 'different reference GGUF shards')
    require(set(ids) == required, 'missing reference prompt')
    return files, ids, refs


def wait_ready(p, port):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        require(p.poll() is None, 'llama-server stopped during initialization')
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            conn.request('GET', '/health')
            if conn.getresponse().status == 200:
                conn.close()
                conn.request('GET', '/props')
                return json.load(conn.getresponse())
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(0.1)
    raise RuntimeError('llama-server readiness timeout')


def read_log(log):
    # Inspect the running server's output without moving its write pointer.
    end = os.fstat(log.fileno()).st_size
    return os.pread(log.fileno(), end, 0).decode(errors='replace')


@contextmanager
def server(a, lanes, kv):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    # Per-slot cache is required for hot prompts. Never transfer state between slots.
    cmd = [
        a.server,
        '--host',
        '127.0.0.1',
        '--port',
        str(port),
        '--offline',
        '--no-webui',
        '-m',
        a.model,
        '--no-mmproj',
        '-ngl',
        'all',
        '-fit',
        'off',
        '-np',
        str(lanes),
        '-c',
        str(CONTEXT * lanes),
        '--cache-ram',
        '0',
        '--no-cache-idle-slots',
        '--no-context-shift',
        '--perf',
        '-md',
        a.draft,
        '-ngld',
        'all',
        '--spec-type',
        'draft-dflash2',
        '--spec-draft-n-max',
        '7',
        '-ctk',
        kv,
        '-ctv',
        kv,
        '-ctkd',
        kv,
        '-ctvd',
        kv,
    ]
    if kv == 'f16':
        cmd.extend(['-fa', 'on'])
    with tempfile.TemporaryFile() as log:
        start = time.perf_counter()
        p = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, stdin=sp.DEVNULL)
        try:
            info = wait_ready(p, port)
            load_s = time.perf_counter() - start
            require(
                info['build_info'] == BUILD and Path(info['model_path']).samefile(a.model),
                'unexpected build or model',
            )
            require(
                info['total_slots'] == lanes and info['default_generation_settings']['n_ctx'] == CONTEXT,
                'unexpected slot count or context',
            )
            startup = read_log(log)
            require(
                "implementation 'draft-dflash2'" in startup
                and 'block_size=8' in startup
                and 'n_max=7' in startup,
                'DFlash2 not initialized',
            )
            # The optional operation over indexed K/V rows can fall back
            # independently of the requested Flash Attention setting.
            fallback = 'Flash Attention over K/V rows not supported' in startup
            yield (
                port,
                p.pid,
                {'load_s': load_s, 'flash_fallback': fallback, 'build': info['build_info']},
            )
        except BaseException:
            print(read_log(log)[-1600:], flush=True)
            raise
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
            try:
                p.wait(timeout=30)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
                raise
        require(p.returncode == 0, f'llama-server returned {p.returncode}')


def request(port, slot, tokens, n, temp, seed, hot, barrier):
    data = json.dumps(
        {
            'prompt': tokens,
            'n_predict': n,
            'temperature': temp,
            'seed': seed,
            'top_k': 0,
            'top_p': 1,
            'min_p': 0,
            'repeat_penalty': 1,
            'frequency_penalty': 0,
            'presence_penalty': 0,
            'cache_prompt': hot,
            'id_slot': slot,
            'stream': True,
            'return_tokens': True,
        }
    ).encode()
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
    parts, ids, first = [], [], None
    try:
        barrier.wait()
        start = time.perf_counter()
        conn.request('POST', '/completion', data, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {response.read(512)!r}')
        for line in response:
            if not line.startswith(b'data: '):
                continue
            packet = json.loads(line[6:])
            require('error' not in packet, str(packet.get('error')))
            if packet['content']:
                first = first or time.perf_counter()
                parts.append(packet['content'])
            ids.extend(packet['tokens'])
            if packet['stop']:
                end = time.perf_counter()
                break
        else:
            raise RuntimeError('incomplete llama.cpp stream')
    finally:
        conn.close()
    m = packet['timings']
    require(packet['id_slot'] == slot and not packet['truncated'], 'wrong slot or truncated context')
    require(packet['tokens_evaluated'] == m['prompt_n'] + m['cache_n'] == len(tokens), 'wrong prompt')
    require(bool(m['cache_n']) == hot, 'unexpected cache reuse')
    require(m['predicted_n'] == packet['tokens_predicted'] == len(ids) == n, 'wrong confirmed count')
    require(m['draft_n'] > 0 and 0 <= m['draft_n_accepted'] <= min(m['draft_n'], n), 'missing draft')
    row = base.measurements(
        start,
        first,
        end,
        ''.join(parts).encode(),
        len(tokens),
        m['cache_n'],
        n,
        'memory' if hot else 'miss',
        m,
    )
    row.update(confirmed_ids=ids, slot=slot)
    return start, end, row


def summarize(records):
    result = {}
    for key in sorted({r['scenario'] for r in records}):
        waves = [w for w in records if w['scenario'] == key and w['round'] >= 0]
        rows = [r for w in waves for r in w['lanes']]
        group = result[key] = {
            k: stats([r[k] for r in rows])
            for k in ('ttft_ms', 'decode_tok_s', 'total_ms', 'cached', 'output')
        }
        for k in ('aggregate_tok_s', 'wave_ms'):
            group[k] = stats([w[k] for w in waves])
        group['acceptance'] = sum(r['engine']['draft_n_accepted'] for r in rows) / sum(
            r['engine']['draft_n'] for r in rows
        )
    return result


def print_summary(report, lanes):
    rate = 'aggregate_tok_s' if lanes > 1 else 'decode_tok_s'
    for case, group in report.items():
        print(
            f'{case:8} {rate} {group[rate]["median"]:.2f} '
            f'first {group["ttft_ms"]["median"]:.2f} ms '
            f'total {group["total_ms"]["median"]:.2f} ms '
            f'accepted {group["acceptance"]:.1%}'
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('server', 'model', 'draft', 'reference', 'out'):
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--preset', choices=PRESETS, required=True)
    a = cli.parse_args()
    lanes, kv, scenarios = PRESETS[a.preset]
    ref_files, ids, refs = read_inputs(a.reference, lanes, scenarios)
    files = base.gguf_shards(a.model) + [a.draft, a.server]
    ident = [base.identity(p) for p in files]
    version = sp.check_output([a.server, '--version'], stderr=sp.STDOUT, text=True).strip()
    require('build 13368, commit 7b923e60a' in version, 'expected official v1.2.0 build')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as out, ThreadPoolExecutor(max_workers=lanes) as pool:

        def emit(obj):
            print(json.dumps(obj, ensure_ascii=False), file=out, flush=True)

        manifest = base.manifest(files, True)
        require(manifest[:-2] == ref_files, 'different main model')
        emit(
            {
                'config': {
                    'utc': datetime.now(timezone.utc).isoformat(),
                    'preset': a.preset,
                    'machine': base.machine(),
                    'version': version,
                    'files': manifest,
                    'references': refs,
                    'lanes': lanes,
                    'context': CONTEXT,
                    'kv': kv,
                    'draft': 'draft-dflash2',
                    'max_draft': 7,
                    'ids': ids,
                    'cases': {k: CASES[k] for k in ids},
                    'blocks': 2,
                    'warmups_per_block': 3,
                    'measurements_per_block': 5,
                }
            }
        )
        records = []
        for block in range(2):
            with server(a, lanes, kv) as (port, pid, ready):
                emit({'start': block, 'ready': ready})
                print(a.preset, block, ready, flush=True)
                request(port, 0, base.short_prompt(a), 16, 0, 42, False, threading.Barrier(1))
                for i in range(-3, 5):
                    for case in scenarios:
                        key = case.removesuffix('-hot')
                        _, _, n, temp, seed = CASES[key]
                        barrier = threading.Barrier(lanes, timeout=10)
                        futures = [
                            pool.submit(request, port, j, ids[key], n, temp, seed, case != key, barrier)
                            for j in range(lanes)
                        ]
                        times = [f.result() for f in futures]
                        wall = (max(x[1] for x in times) - min(x[0] for x in times)) * 1000
                        rows = [x[2] for x in times]
                        wave = {
                            'block': block,
                            'round': i if i < 0 else block * 5 + i,
                            'scenario': case,
                            'lanes': rows,
                            'wave_ms': wall,
                            'aggregate_tok_s': 1000 * n * lanes / wall,
                        }
                        emit(wave)
                        records.append(wave)
                        print(
                            f'{block} {i:2} {case:8} first {rows[0]["ttft_ms"]:7.1f} ms '
                            f'decode {rows[0]["decode_tok_s"]:5.1f} wall {wall:7.1f} ms '
                            f'aggregate {wave["aggregate_tok_s"]:.1f} tok/s',
                            flush=True,
                        )
                emit({'stop': block, 'process_peaks': base.process_peaks(pid)})
            require(ident == [base.identity(p) for p in files], 'weights or executable changed')
        report = summarize(records)
        emit({'summary': report})
        print_summary(report, lanes)


if __name__ == '__main__':
    main()
