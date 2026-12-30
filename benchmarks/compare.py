#!/usr/bin/env python3
"""Independent, offline BQEngine / Splash 1.9.3 client. No Python in the engine.

Each process serves one round and exits before its peer starts, so two 25 GiB
copies do not compete for unified memory. Loading and priming are not timed.
"""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import re
import shutil
import socket
import statistics
import subprocess as sp
import tempfile
import time
import uuid


FIELD_TASK = '\nDescribe how to plan a week-long field study in a forest, including equipment and safety.\nFirst,'


def field_notes(start, size):
    """Distinct synthetic field records for the same ending as the repeated English prompt."""
    sites = ('ridge', 'valley', 'riverbank', 'trail', 'clearing', 'slope', 'marsh', 'grove')
    trees = ('pine', 'oak', 'spruce', 'birch', 'cedar', 'fir', 'maple', 'ash')
    lines = []
    for i in range(start, start + size):
        rng = random.Random(i)
        lines.append(f'Plot {i}: {rng.choice(sites)}, {rng.randint(1, 99)} {rng.choice(trees)} trees, '
                     f'canopy {rng.randint(12, 98)}%, soil moisture {rng.randint(10, 85)}%, '
                     f'elevation {rng.randint(50, 2800)} m.\n')
    return ''.join(lines)


CASES = {
    'code': ('def offset_{0}(x: int) -> int:\n    return x + {0}\n\n',
             '\n\ndef longest_increasing_subsequence(values: list[int]) -> list[int]:\n    """Return an actual longest increasing subsequence in O(n log n) time."""\n    '),
    'en': ('Item {0}: the field team examined trees, water and soil near the observatory.\n', FIELD_TASK),
    'en-notes': (None, FIELD_TASK),
    'zh': ('第{0}次观测：记录水温、气温和附近植被的变化。\n',
           '\n请写一篇详细的野外考察报告，包括行程、测量方法、结果与建议。\n考察报告\n一、'),
    'math': ('Example {0}: check that a sum of consecutive odd numbers is a square.\n',
             '\nProve by induction that the sum of the first n positive odd numbers is n squared. Explain every step.\nProof:'),
}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def configure_model(a):
    # Identify the architecture from the GGUF instead of assuming it from
    # a display name. Splash still receives the precise local file paths.
    raw = sp.check_output([a.bin, 'inspect', a.model]).splitlines()[0].decode()
    arch = dict(field.split('=') for field in raw.split() if '=' in field)['architecture']
    supported = {'qwen4exp': ('Qwen4-35B-A3B', 'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL'),
                 'inkling2_loop': ('Inkling-2-Mini', 'unsloth/Inkling-2-Mini-GGUF:UD-IQ1_S')}
    require(arch in supported, f'unsupported benchmark architecture {arch}')
    a.family, default = supported[arch]
    a.repo = a.repo or default


def inkling(a):
    return getattr(a, 'family', None) == 'Inkling-2-Mini'


def short_prompt(a):
    # Both five-token priming inputs are independent of the measured cases.
    return [371, 151451, 149879, 151194, 149884] if inkling(a) else [760, 6511, 314, 9338, 369]


def inputs(a):
    def ids(text):
        raw = sp.check_output([a.bin, 'tokenize', '--model', a.model, '--prompt', text])
        return json.loads(raw.split(b'\n', 1)[0])
    block, tail = CASES[a.case]
    end = ids(tail)
    require(a.tokens >= len(end), 'input too short for the selected case')
    if a.case == 'en-notes':
        # Bound the size of each tokenizer argument without cycling back
        # to earlier records. Keep the end IDs at exactly the same offset.
        body, start, size = [], 1, 256
        while len(body) < a.tokens - len(end):
            chunk = ids(field_notes(start, size))
            require(chunk, 'empty field note tokenization')
            body.extend(chunk)
            start += size
        return body[:a.tokens-len(end)] + end
    body = ids(''.join(block.format(i) for i in range(128)))
    return (body * math.ceil(a.tokens / len(body)))[:a.tokens-len(end)] + end


def digest(data):
    return hashlib.sha256(data).hexdigest()


def machine():
    def read(*args):
        return sp.check_output(args, text=True).strip()
    return dict(chip=read('sysctl', '-n', 'machdep.cpu.brand_string'),
                memory_bytes=int(read('sysctl', '-n', 'hw.memsize')),
                macos=read('sw_vers', '-productVersion'))


def gguf_shards(model):
    match = re.fullmatch(r'(.+)-([0-9]{5})-of-([0-9]{5})\.gguf', model.name)
    if not match:
        return [model]
    prefix, first, total = match.groups()
    require(int(first) == 1 and 1 <= int(total) <= 128, 'expected the first GGUF shard')
    return [model.with_name(f'{prefix}-{i:05}-of-{total}.gguf') for i in range(1, int(total) + 1)]


def model_files(model, draft):
    """Resolve all split names beside the first shard, before following symlinks."""
    files = gguf_shards(model)
    files.extend([draft / 'model.safetensors', draft / 'config.json'])
    require(all(f.is_file() for f in files), 'incomplete local GGUF or DFlash2 bundle')
    return files


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def manifest(files, full):
    entries = []
    for path in files:
        entry = dict(name=path.name, bytes=path.stat().st_size)
        if full:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(8 << 20), b''):
                    h.update(chunk)
            entry['sha256'] = h.hexdigest()
        entries.append(entry)
    return entries


def measurements(start, first, end, text, prompt, cached, count, source, internal):
    # Quality checks also ask for one-token answers. Performance runs
    # separately require the entire requested budget (at least three).
    require(first and start < first < end and count >= 1, 'no confirmed completion')
    return dict(prompt=prompt, cached=cached, output=count, source=source,
                ttft_ms=(first-start)*1000, total_ms=(end-start)*1000,
                decode_tok_s=(count-1)/(end-first), prefill_tok_s=(prompt-cached)/(first-start),
                text_sha256=digest(text), text=text.decode('utf-8'), engine=internal)


def bq_request(p, tokens, *, keep_ids=False):
    line = (' '.join(map(str, tokens))+'\n').encode()
    start = time.perf_counter()
    p.stdin.write(line)
    p.stdin.flush()
    first, ids = None, []
    while True:
        line = p.stdout.readline()
        if not line.startswith(b'token '):
            break
        first = first or time.perf_counter()
        ids.append(int(line.split()[1]))
    require(line.startswith(b'done '), f'invalid BQEngine response: {line[:160]!r}')
    stats = dict(kv.split('=') for kv in line.decode().split()[1:])
    size = int(stats.pop('bytes'))
    text = p.stdout.read(size)
    require(len(text) == size and p.stdout.read(1) == b'\n', 'truncated completion')
    end = time.perf_counter()
    require(len(ids) == int(stats['output_tokens']), 'stream/confirmed count mismatch')
    result = measurements(start, first, end, text, int(stats['prompt_tokens']),
                          int(stats['cached_tokens']), len(ids), stats['cache'], stats)
    if keep_ids:
        result['confirmed_ids'] = ids
    return result


def splash_request(a, port, tokens, salt):
    data = json.dumps(dict(model=a.repo, prompt=tokens, max_tokens=a.generate, stream=True,
                           stream_options={'include_usage': True}, cache_salt=salt,
                           temperature=a.temperature, seed=a.seed, top_k=0, min_p=0, top_p=1,
                           frequency_penalty=0, presence_penalty=0, repetition_penalty=1))
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=7200)
    parts, first, usage, metrics = [], None, None, None
    try:
        start = time.perf_counter()
        c.request('POST', '/v1/completions', data, {'Content-Type': 'application/json'})
        response = c.getresponse()
        if response.status != 200:
            raise RuntimeError(f'Splash HTTP {response.status}: {response.read(512)!r}')
        for line in response:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                break
            packet = json.loads(line[6:])
            require('error' not in packet, str(packet.get('error')))
            for choice in packet['choices']:
                if choice['text']:
                    first = first or time.perf_counter()
                    parts.append(choice['text'])
            if packet.get('usage'):
                usage, metrics = packet['usage'], packet['metrics']
        else:
            raise RuntimeError('missing Splash [DONE]')
        end = time.perf_counter()
    finally:
        c.close()
    require(usage and metrics, 'missing Splash usage / metrics')
    detail = usage['prompt_tokens_details']
    source = detail['state_source'] or 'miss'
    require(metrics['decode']['tokens'] == usage['completion_tokens']-1, 'invalid decode count')
    internal = {**metrics['request_latency'], **metrics['speculation']}
    return measurements(start, first, end, ''.join(parts).encode(), usage['prompt_tokens'],
                        detail['cached_tokens'], usage['completion_tokens'], source, internal)


def wait_ready(p, port):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        require(p.poll() is None, 'Splash stopped before readiness')
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            c.request('GET', '/ready')
            if c.getresponse().status == 200:
                break
        except (OSError, http.client.HTTPException):
            pass
        finally:
            c.close()
        time.sleep(0.2)
    else:
        raise RuntimeError('Splash readiness timeout')
    return status(port)


def status(port):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        c.request('GET', '/status')
        response = c.getresponse()
        require(response.status == 200, f'Splash /status HTTP {response.status}')
        return json.load(response)
    finally:
        c.close()


def splash_settings(a, info):
    plan = info['memory_plan']
    model, budget = plan['model'], plan['budget']
    actual, disk = info['memory_actual'], info['disk']
    limit = info['memory_governor']['limit_bytes']
    require(plan['valid'] and info['maximum_context_tokens'] == a.context and info['verify_rows'] == a.rows,
            'Splash did not honor the context / verification settings')
    require(limit == budget['configured_memory_limit_bytes'] == a.memory << 20,
            'Splash did not honor the memory budget')
    require(Path(model['model_name']).samefile(a.model), 'wrong Splash GGUF file')
    require(model['kv_format'] == 'bf16' and model['state_format'] == 'fp32', 'wrong Splash KV / state')
    require(budget['draft_weights_bytes'] > 0 and budget['concurrent_requests'] == 1,
            'missing Splash draft or wrong concurrency')
    precision = info['identity']['cache']['activations']
    require(precision == 'bf16', 'wrong Splash activation precision')
    if inkling(a):
        require(info['streamed_table'] is None and model['attention_layers'] == 48
                and model['kv_heads'] == 8 and model['head_dimension'] == 128, 'wrong Inkling model layout')
        ple = 0
    else:
        ple = info['streamed_table']['cache_bytes']
        require((32 << 20) - 512 < ple <= 32 << 20, 'wrong Splash PLE budget')
    if a.cache == 'ssd':
        require(disk['persistent'] and 0 < disk['limit_bytes'] <= a.cache_mib << 20, 'wrong Splash SSD budget')
    else:
        require(not disk['limit_bytes'], 'unexpected Splash disk cache')
    return dict(max_context=info['maximum_context_tokens'], verify_rows=info['verify_rows'],
                activations=precision, attention_layers=model['attention_layers'],
                kv=model['kv_format'], state=model['state_format'], ple_bytes=ple,
                memory_limit_bytes=limit, draft_resident_bytes=budget['draft_weights_bytes'],
                actual_bytes=actual['current_bytes'], peak_bytes=actual['peak_bytes'],
                disk_limit_bytes=disk['limit_bytes'], disk_read_bytes=disk['read_bytes'],
                reused_disk_tokens=info['cache']['reused_disk_tokens'], thermal=info['thermal_state'])


def check_kernel_layout(settings):
    """Accept reports predating dispatch fields, validate a complete set otherwise."""
    names = {'Inkling-2-Mini': 'inkling_kernels', 'Qwen4-35B-A3B': 'qwen_kernels'}
    fields = set(names.values()).intersection(settings)
    if not fields and 'draft_projection' not in settings:
        return None
    family = settings.get('family')
    field = names.get(family)
    require(fields == {field}, f'unexpected kernel fields for family {family}')
    layout = settings[field]
    require(layout in ('standard', 'tiled'), f'unexpected {family} kernels')
    if layout == 'tiled':
        require(settings['activations'] == settings['kv'] == 'bf16'
                and int(settings.get('mapped_expert_bytes', -1)) == 0, f'invalid tiled {family} settings')
    projection = 'off' if settings['draft'] == 'off' else 'af4g64' if layout == 'tiled' else 'bf16'
    require(settings.get('draft_projection') == projection, f'wrong {family} draft projection')
    return family, layout


def bq_settings(a, ready, *, target_only=False):
    settings = dict(field.split('=') for field in ready.decode().split()[1:])
    require(settings['draft'] == ('off' if target_only else 'dflash2-bf16')
            and settings['verify_rows'] == a.rows, 'wrong BQEngine draft or verification mode')
    require(settings['activations'] == a.activations, 'wrong BQEngine activation precision')
    require(settings['kv'] == 'bf16' and settings['state'] == 'fp32', 'wrong BQEngine KV / state')
    if 'family' in settings or inkling(a):
        require(settings.get('family') == a.family, 'wrong BQEngine model family')
    check_kernel_layout(settings)
    require(int(settings['max_context']) == a.context and int(settings['ple_bytes']) == (0 if inkling(a) else 32 << 20) and
            int(settings['metal_limit_bytes']) == a.memory << 20, 'wrong BQEngine context or budget')
    return settings


def process_peak(proc, pid):
    # Darwin <sys/resource.h>: rusage_info_v4, 296 bytes; ri_phys_footprint
    # at offset 72 and ri_lifetime_max_phys_footprint at offset 240.
    info = (ctypes.c_uint64 * 37)()
    invalid = []
    # Re-read a contradictory snapshot once, after the timed request.
    # Never estimate a lifetime peak from the current footprint.
    for _ in range(2):
        require(proc.proc_pid_rusage(pid, 4, ctypes.byref(info)) == 0, 'cannot read process footprint')
        current, peak = info[9], info[30]
        if 0 < current <= peak:
            return peak
        invalid.append((current, peak))
    raise RuntimeError(f'invalid Darwin footprint counters for pid {pid}: {invalid}')


def process_peaks(root):
    # The Homebrew frontend starts a separate Metal worker. wait4 on just the
    # frontend misses the model. Query only our own child tree, outside timing.
    proc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    pending = [root]
    peaks = []
    while pending:
        pid = pending.pop()
        peaks.append(process_peak(proc, pid))
        children = (ctypes.c_int * 32)()
        require(proc.proc_listchildpids(pid, children, ctypes.sizeof(children)) >= 0 and not children[-1],
                'cannot enumerate engine children')
        pending.extend(child for child in children if child)
    return peaks


@contextmanager
def engine(a, name, cache, *, target_only=False, keep_ids=False):
    bq = name == 'bq'
    require(bq or not (target_only or keep_ids), 'target and token checks require BQEngine')
    if bq:
        args = [a.bin, 'run', '--ids-stdin', '--model', a.model, '--draft', 'off' if target_only else a.draft,
                '--max-context', str(a.context), '--max-tokens', str(a.generate),
                '--max-memory-mib', str(a.memory), '--verify-rows', a.rows, '--kv-format', 'bf16',
                '--activations', a.activations, '--temperature', str(a.temperature), '--seed', str(a.seed)]
        if not inkling(a):
            args += ['--ple-rows', '65536']
        if a.cache == 'hot':
            args += ['--prefix-mib', str(a.cache_mib)]
        if a.cache == 'ssd':
            args += ['--ssd-dir', cache, '--ssd-mib', str(a.cache_mib)]
        if getattr(a, 'cache_prefix_tokens', None) is not None:
            args += ['--cache-step', str(a.cache_prefix_tokens)]
    else:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        args = ['splash', 'serve', '--model', a.repo, '--model-dir', a.model, '--draft-model', a.draft,
                '--offline', '--host', '127.0.0.1', '--port', str(port), '--language-only', '--no-webui',
                '--max-concurrent-requests', '1', '--max-memory', f'{a.memory}M', '--max-context', str(a.context),
                '--verify-rows', a.rows, '--weights', 'original', '--activations', 'bf16',
                '--kv-format', 'bf16', '--cached-states', 'exact',
                '--request-timeout', '2h', '--reasoning-effort', 'off']
        if not inkling(a):
            args += ['--state-format', 'fp32', '--ple-memory', '32M', '--ple-file-cache', 'on']
        if a.cache == 'ssd':
            args += ['--max-cache-disk', f'{a.cache_mib}M', '--persistent-cache', '--cache-dir', cache]
        else:
            args += ['--max-cache-disk', '0']
    with tempfile.TemporaryFile() as log:
        p = sp.Popen(args, stdin=sp.PIPE if bq else sp.DEVNULL, stdout=sp.PIPE if bq else log, stderr=log)
        runtime = {}
        try:
            if bq:
                ready = p.stdout.readline()
                require(ready.startswith(b'ready '), 'BQEngine did not become ready')
                runtime.update(bq_settings(a, ready, target_only=target_only))
                yield (lambda ids, salt: bq_request(p, ids, keep_ids=keep_ids)), runtime
            else:
                splash_settings(a, wait_ready(p, port))
                yield (lambda ids, salt: splash_request(a, port, ids, salt)), runtime
                runtime.update(splash_settings(a, status(port)))
            runtime['process_peaks'] = process_peaks(p.pid)
        except Exception:
            log.seek(max(0, log.tell()-1600))
            print(log.read().decode(errors='replace'), flush=True)
            raise
        finally:
            if bq:
                p.stdin.close()
            elif p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=40)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
                raise
            if bq:
                p.stdout.close()
        require(p.returncode == 0, f'{name} exited {p.returncode}')


def cache_seed(ids, prefix, cache):
    if prefix is None:
        return ids
    require(cache in ('hot', 'ssd') and type(prefix) is int and 32 <= prefix < len(ids),
            'cache prefix needs a hot or SSD run with 32 or more shared tokens and a suffix')
    # Splash saves a replay point before the final prompt token. Put a
    # different token there so both engines can reuse exactly the same IDs.
    other = next((v for v in ids if v != ids[prefix]), int(ids[prefix] == 0))
    return ids[:prefix] + [other]


def run_one(a, name, ids):
    salt = uuid.uuid4().hex
    prefix = getattr(a, 'cache_prefix_tokens', None)
    seed_ids = cache_seed(ids, prefix, a.cache)
    with tempfile.TemporaryDirectory(prefix='bq-pair-') as cache:
        if a.cache == 'ssd':
            with engine(a, name, cache) as (request, _):
                saved = request(seed_ids, salt)
                require(not saved['cached'], 'unexpected cache hit when seeding SSD')
        with engine(a, name, cache) as (request, runtime):
            # Prime runtime pipelines with a distinct, short raw prompt.
            request(short_prompt(a), salt+'-prime')
            if a.cache == 'hot':
                seed = request(seed_ids, salt)
                require(not seed['cached'], 'unexpected cache hit when seeding RAM')
            row = request(ids, salt)
    row['runtime'] = runtime
    row['process_peak_bytes'] = max(runtime['process_peaks'])
    row['engine_peak_bytes'] = int(row['engine']['metal_peak_bytes']) if name == 'bq' else runtime['peak_bytes']
    require(0 < row['engine_peak_bytes'] <= a.memory << 20, f'{name} outside the configured engine budget')
    require(int(row['engine']['cycles']) > 0, 'missing speculative decode cycles')
    if name == 'bq':
        require(int(row['engine']['invalid_cache']) == 0, 'BQEngine encountered a bad cache entry')
    require(row['prompt'] == len(ids), 'input token count mismatch')
    require(row['output'] == a.generate, f'early stop: {row["output"]}/{a.generate}; change the case')
    if a.cache == 'cold':
        require(not row['cached'] and row['source'] == 'miss', 'cold run reused a prefix')
    else:
        sources = ('memory',) if a.cache == 'hot' else ('disk', 'ssd')
        require(0 < row['cached'] <= len(ids) and row['source'] in sources, f'wrong cache state: {row}')
        if prefix is not None:
            require(row['cached'] == prefix, f'{name}: expected {prefix} cached tokens, got {row["cached"]}')
        if a.cache == 'ssd' and name == 'splash':
            require(runtime['reused_disk_tokens'] >= row['cached'] and runtime['disk_read_bytes'] > 0,
                    'Splash /status did not confirm SSD reuse')
    return row


def summarize(rows):
    def stats(values):
        return dict(median=statistics.median(values), p95=sorted(values)[math.ceil(.95*len(values))-1],
                    stdev=statistics.stdev(values) if len(values)>1 else None)
    results = {}
    for name in ('bq', 'splash'):
        results[name] = {key: stats([r[name][key] for r in rows])
                         for key in ('ttft_ms', 'total_ms', 'decode_tok_s', 'prefill_tok_s', 'cached',
                                     'engine_peak_bytes', 'process_peak_bytes')}
    results['same_text'] = sum(r['bq']['text_sha256'] == r['splash']['text_sha256'] for r in rows)
    results['pairs'] = len(rows)
    results['unique_texts'] = {name: len({r[name]['text_sha256'] for r in rows})
                               for name in ('bq', 'splash')}
    # A cache hit can leave different numbers of tokens to process. Only cold
    # TTFT gives a comparable prompt throughput for the same amount of work.
    checks = {'ttft_ms': False, 'total_ms': False, 'decode_tok_s': True}
    if all(r[name]['cached'] == 0 for r in rows for name in ('bq', 'splash')):
        checks['prefill_tok_s'] = True
    ratios = {}
    for key, higher in checks.items():
        ratio = results['bq'][key]['median'] / results['splash'][key]['median']
        ratios[key] = dict(bq_over_splash=ratio, meets_median_target=ratio >= 1 if higher else ratio <= 1)
    results['comparison'] = ratios
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True, help='first GGUF shard (retain .gguf filename)')
    cli.add_argument('--draft', type=Path, required=True, help='DFlash2 BF16 directory')
    cli.add_argument('--repo', help='Splash API name (default from the GGUF architecture)')
    cli.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    cli.add_argument('--out', type=Path, required=True, help='new JSONL report')
    cli.add_argument('--rows', choices=['auto', 'all'], default='auto')
    cli.add_argument('--cache', choices=['cold', 'hot', 'ssd'], default='cold')
    cli.add_argument('--case', choices=CASES, default='code')
    cli.add_argument('--tokens', type=int, default=512)
    cli.add_argument('--generate', type=int, default=64)
    cli.add_argument('--context', type=int, default=8192)
    cli.add_argument('--memory', type=int, default=27648, help='Metal budget per engine (MiB)')
    cli.add_argument('--cache-mib', type=int, default=1024)
    cli.add_argument('--cache-prefix-tokens', type=int, default=argparse.SUPPRESS,
                     help='seed a different prompt sharing this many IDs and require that exact cache hit')
    cli.add_argument('--activations', choices=['bf16', 'fp32'], default='bf16',
                     help='BQEngine projection inputs; Splash uses bf16')
    cli.add_argument('--temperature', type=float, default=0.)
    cli.add_argument('--seed', type=int, default=42)
    cli.add_argument('--smoke', action='store_true', help='one diagnostic pair only; not acceptance')
    cli.add_argument('--record-text', action='store_true',
                     help='also store confirmed completions from the built-in prompts in the report')
    a = cli.parse_args()
    configure_model(a)
    require(a.tokens + a.generate <= a.context and a.generate >= 3, 'invalid token budget for DFlash2')
    require(a.memory > 0 and a.cache_mib > 0 and 0 <= a.temperature <= 100, 'invalid memory or sampling')
    files = model_files(a.model, a.draft)
    identities = [identity(f) for f in files]
    version = sp.check_output(['splash', '--version'], text=True).strip()
    require(version == 'Splash 1.9.3', f'unexpected version {version}')
    warm, runs = (0, 1) if a.smoke else (3, 10)
    rows = []
    with tempfile.TemporaryDirectory(prefix='bq-bench-') as tmp, a.out.open('x') as out:
        a.bin = Path(shutil.copy2(a.bin, Path(tmp)/'bqengine'))
        ids = inputs(a)
        config = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
        if 'cache_prefix_tokens' in config:
            config['cache_seed_ids'] = cache_seed(ids, a.cache_prefix_tokens, a.cache)
        config.update(version=version, machine=machine(), started_utc=datetime.now(timezone.utc).isoformat(),
                      target=a.model.name, draft_bytes=(a.draft/'model.safetensors').stat().st_size,
                      files=manifest(files, not a.smoke),
                      weights='original', kv='bf16', state='fp32', activations={'bq': a.activations, 'splash': 'bf16'},
                      peak_scope={'bq': 'observed Metal allocations', 'splash': 'memory_actual.peak_bytes',
                                  'process': 'largest individual Darwin lifetime physical footprint through request end; not a sum'},
                      transport={'bq': 'stdin/stdout confirmed IDs', 'splash': 'loopback SSE completion text'},
                      binary_sha256=digest(a.bin.read_bytes()), ids=ids, prime_ids=short_prompt(a), warmup=warm, runs=runs)
        print(json.dumps({'config': config}), file=out, flush=True)
        require(identities == [identity(f) for f in files], 'model files changed while hashing')
        for i in range(-warm, runs):
            pair = {'round': i, 'warmup': i < 0}
            for name in ('bq', 'splash'):
                r = pair[name] = run_one(a, name, ids)
                require(identities == [identity(f) for f in files], 'model files changed during comparison')
                if not a.record_text:
                    del r['text']
                print(f'{i:3} {name:6} TTFT {r["ttft_ms"]:.2f} ms, decode {r["decode_tok_s"]:.2f} tok/s, '
                      f'{r["output"]} confirmed, reused {r["cached"]}', flush=True)
            print(json.dumps(pair), file=out, flush=True)
            if i >= 0:
                rows.append(pair)
        result = summarize(rows)
        print(json.dumps({'summary': result}), file=out)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
