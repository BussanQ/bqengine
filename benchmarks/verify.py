#!/usr/bin/env python3
"""End-to-end, local GGUF regression. Compare target-only, auto and all by ID and logit."""
import argparse
import json
from pathlib import Path
import re
import subprocess as sp
import tempfile
from compare import CASES, check_kernel_layout, configure_model, digest, inkling, inputs, require, short_prompt


def generate(a, prompts, mode, cache):
    binary = a.reference_bin if mode == 'off' and a.reference_bin else a.bin
    args = [binary, 'run', '--model', a.model, '--ids-stdin', '--trace',
            '--max-context', str(a.context), '--max-tokens', str(a.generate),
            '--seed', str(a.seed), '--temperature', str(a.temperature),
            '--kv-format', a.kv, '--activations', a.activations, '--draft', 'off' if mode == 'off' else a.draft]
    if a.memory:
        args += ['--max-memory-mib', str(a.memory)]
    if mode != 'off':
        args += ['--verify-rows', mode]
    if mode != 'off' and cache is not None:
        args += ['--prefix-mib', str(a.cache_mib),
                 '--ssd-dir', cache, '--ssd-mib', str(a.cache_mib), '--cache-step', str(a.cache_step)]
    raw = ''.join(' '.join(map(str, ids)) + '\n' for ids in prompts)
    p = sp.run(args, input=raw.encode(), stdout=sp.PIPE, stderr=sp.PIPE)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-1024:])
    traces = p.stderr.decode().split('prompt=')[1:]
    out = p.stdout
    require(out.startswith(b'ready '), 'process did not become ready')
    ready, out = out.split(b'\n', 1)
    settings = dict(field.split('=') for field in ready.decode().split()[1:])
    require(settings['activations'] == a.activations and settings['kv'] == a.kv and settings['state'] == 'fp32',
            'wrong projection, KV or recurrent precision')
    require(settings['draft'] == ('off' if mode == 'off' else 'dflash2-bf16'), 'unexpected draft configuration')
    if 'family' in settings or inkling(a):
        require(settings.get('family') == a.family, 'wrong BQEngine model family')
    layout = check_kernel_layout(settings)
    if binary == a.bin:
        require(layout == getattr(a, 'kernel_layout', layout),
                'target kernel layout changed between runs')
        a.kernel_layout = layout
    if layout:
        print(f'{mode:4} {layout[0]} kernels={layout[1]} draft_projection={settings["draft_projection"]}', flush=True)
    require(mode == 'off' or settings['verify_rows'] == mode, 'wrong verification mode')
    results = []
    require(len(traces) == len(prompts), 'missing trace')
    for i, trace in enumerate(traces):
        pairs = re.findall(r'^id=(\d+) logit=(-?\d+\.\d+)$', trace, re.M)
        ids = []
        while out.startswith(b'token '):
            line, out = out.split(b'\n', 1)
            ids.append(int(line.split()[1]))
        line, out = out.split(b'\n', 1)
        require(line.startswith(b'done '), 'missing result')
        stats = dict(chunk.split('=') for chunk in line.decode().split()[1:])
        n = int(stats['bytes'])
        require(out[n:n+1] == b'\n', 'invalid response frame')
        stats['text_sha256'] = digest(out[:n])
        out = out[n+1:]
        require(len(ids) == int(stats['output_tokens']) and len(pairs) in (len(ids), len(ids)+1), 'invalid trace length')
        require(ids == [int(t) for t, _ in pairs[:len(ids)]], 'stream differs from target trace')
        require(int(stats['prompt_tokens']) == len(prompts[i]), 'wrong input length')
        if 'target_passes' in stats:
            calls, cycles = int(stats['target_passes']), int(stats['cycles'])
            require(calls == len(pairs) - 1 if mode == 'off' else cycles <= calls <= cycles + 1,
                    'wrong number of target passes')
        if stats['cached_tokens'] == stats['prompt_tokens']:
            require(int(stats.get('prefill_replayed_tokens', 0)) == 0, 'exact hit replayed prompt rows')
            require(float(stats.get('write_behind_ms', 0)) == 0, 'exact hit rewrote an SSD snapshot')
        trace_sha = digest(json.dumps(pairs, separators=(',', ':')).encode())
        print(f'{mode:4} prompt={len(prompts[i]):5} output={len(ids):3} cache={stats["cache"]}:{stats["cached_tokens"]} '
              f'accepted={stats["accepted"]}/{stats["proposed"]} trees={stats["trees"]} redirects={stats["redirects"]} '
              f'wide={stats.get("wide_copies", "0")} replays={stats.get("delta_replays", "0")} '
              f'target_passes={stats.get("target_passes", "-")} '
              f'prefill_replayed={stats.get("prefill_replayed_tokens", "0")} '
              f'ttft_ms={stats["ttft_ms"]} decode_tok_s={stats["decode_tok_s"]} '
              f'lookup_ms={stats.get("lookup_ms", "-")} restore_ms={stats.get("restore_ms", "-")} '
              f'store_ms={stats.get("store_ms", "-")} invalid={stats["invalid_cache"]} '
              f'write_behind_ms={stats.get("write_behind_ms", "-")} write_wait_ms={stats.get("write_wait_ms", "-")} '
              f'metal_peak_bytes={stats["metal_peak_bytes"]} trace_sha256={trace_sha}', flush=True)
        results.append((pairs, stats))
    require(not out, 'unexpected trailing output')
    return results


def match_trace(expected, actual, label):
    require(len(expected) == len(actual) and len(actual) > 1,
            f'{label}: trace lengths {len(expected)} vs {len(actual)}')
    for i, (ref, got) in enumerate(zip(expected, actual)):
        require(ref == got, f'{label} index {i}: expected {ref}, got {got}')


def check_single(a, prompt):
    # A full-length target prefill can take minutes. Compare one independent
    # prefill per mode, with neither the target nor the verifiers reusing it.
    expected, = generate(a, [prompt], 'off', None)
    for mode in ('auto', 'all'):
        (pairs, stats), = generate(a, [prompt], mode, None)
        require(stats['cache'] == 'miss' and int(stats['invalid_cache']) == int(stats['snapshots']) == 0,
                'expected a cold prefill without snapshots')
        match_trace(expected[0], pairs, mode)
        require(stats['text_sha256'] == expected[1]['text_sha256'], f'{mode}: decoded text differs')
        print(f'{mode}: {len(pairs)} target IDs and five-decimal logits matched, '
              f'text_sha256={stats["text_sha256"]}', flush=True)


def check_history(a, root):
    def ids(text):
        raw = sp.check_output([a.bin, 'tokenize', '--model', a.model, '--prompt', text])
        return json.loads(raw.split(b'\n', 1)[0])

    # An exact repeat, changing numbers after identical labels, and a switch
    # after two identical continuations exercise different copy decisions.
    label = ': because this is the next item in the list, the integer to write here is'
    examples = (list(range(11)), [8, 8, 8, 8, 8, 8])
    prompts = [ids('one two three four five six seven eight nine ten eleven twelve '
                   'thirteen fourteen fifteen sixteen.\n' * 10)]
    for values in examples:
        body = ''.join(f'Item {i}{label} {i}.\n' for i in values)
        prompts.append(ids(body + f'Item {values[-1]+1}{label}'))
    # Two earlier runs agree for 14 more tokens, but extending the lookup
    # to a different country should break the copy after its first word.
    question = ('\nPlease write down the name of the capital city of the country '
                'given above. The capital')
    footer = '\nThis completes the current entry in the list of questions and answers for this exercise.\n\n'
    prompts.append(ids(('Country: France' + question + ' is Paris.' + footer) * 3
                       + 'Country: Italy' + question))
    require(max(map(len, prompts)) + a.generate <= a.context, 'history probes exceed context')
    reference = generate(a, prompts, 'off', root)
    for mode in ('auto', 'all'):
        results = generate(a, prompts, mode, root)
        for i, ((baseline, _), (pairs, stats)) in enumerate(zip(reference, results)):
            match_trace(baseline, pairs, f'{mode} history {i}')
            require(stats['cache'] == ('miss' if mode == 'auto' else 'ssd'), 'unexpected history cache')
        wide = sum(int(stats['wide_copies']) for _, stats in results)
        replays = sum(int(stats['delta_replays']) for _, stats in results)
        require((wide > 0) == (mode == 'auto'), f'unexpected wide copy count in {mode}: {wide}')
        require(0 <= replays <= wide, 'impossible number of DeltaNet replays')
        print(f'{mode}: {sum(len(p) for p, _ in results)} history IDs and logits matched, '
              f'{wide} wide copies, {replays} early rejections replayed', flush=True)


def check_cache(a, prompt, suffix, root):
    # A second restart must restore the newly persisted extension itself,
    # not just find the earlier base and silently compute the suffix again.
    cold, hot = generate(a, [prompt, prompt], 'auto', root)
    restart, extended, repeated = generate(a, [prompt, prompt + suffix, prompt + suffix], 'all', root)
    restored, = generate(a, [prompt + suffix], 'auto', root)
    for (pairs, stats), source, count in [
        (cold, 'miss', 0), (hot, 'memory', len(prompt)), (restart, 'ssd', len(prompt)),
        (extended, 'memory', len(prompt)), (repeated, 'memory', len(prompt) + len(suffix)),
        (restored, 'ssd', len(prompt) + len(suffix)),
    ]:
        require(stats['cache'] == source and int(stats['cached_tokens']) == count,
                f'expected {source}:{count}, got {stats}')
        require(int(stats['invalid_cache']) == 0 and len(pairs) > 1, 'invalid cache or empty output')
    for expected, actual, label in [(cold, hot, 'cold/RAM'), (cold, restart, 'cold/SSD'),
                                    (extended, repeated, 'append/RAM'), (extended, restored, 'append/SSD')]:
        match_trace(expected[0], actual[0], label)
    # Inkling stores per-visit window tails, not Qwen's sealed KV pages.
    shared = 0 if inkling(a) else len(prompt) // 1024 * 1024 * 10 * 1152 * (2 if a.kv == 'bf16' else 4)
    require(int(extended[1]['shared_kv_bytes']) == int(extended[1]['ssd_prefix_bytes']) == shared,
            'extension did not reuse the expected number of sealed KV bytes')
    if not inkling(a) and 'write_behind_ms' in cold[1]:
        for _, stats in (cold, extended):
            require(int(stats['snapshots']) == 1 and float(stats['write_behind_ms']) > 0
                    and float(stats['write_wait_ms']) >= 0, 'missing final SSD write')
    print(f'{len(prompt)}-token prefix: cold / RAM / SSD matched; extension / RAM / SSD matched; '
          f'{shared} sealed KV bytes reused', flush=True)
    if a.check_corruption:
        # Only modify snapshots from this isolated TemporaryDirectory. Damage
        # the last sealed Qwen page or the last Inkling byte before the checksum.
        count = len(prompt) + len(suffix)
        files = list(Path(root).glob(f'bqengine-*/{count:08x}-*.bqp'))
        base = list(Path(root).glob(f'bqengine-*/{len(prompt):08x}-*.bqp'))
        require(len(files) == len(base) == 1, 'increase --cache-mib to retain both snapshots')
        end = count // 1024 * 1024 * 10 * 1152 * (2 if a.kv == 'bf16' else 4)
        require(end > 0, 'corruption check needs a full KV page')
        with files[0].open('r+b') as f:
            if inkling(a):
                end = f.seek(-8, 2)
            f.seek(end-1)
            original = f.read(1)
            require(len(original) == 1, 'incomplete extension page')
            f.seek(end-1)
            f.write(bytes([original[0] ^ 1]))
        repaired, = generate(a, [prompt + suffix], 'all', root)
        stats = repaired[1]
        require(stats['cache'] == 'ssd' and int(stats['cached_tokens']) == len(prompt)
                and int(stats['invalid_cache']) == 1 and int(stats['snapshots']) == 1,
                f'did not fall back to the valid shorter snapshot: {stats}')
        replay, = generate(a, [prompt + suffix], 'auto', root)
        stats = replay[1]
        require(stats['cache'] == 'ssd' and int(stats['cached_tokens']) == count
                and int(stats['invalid_cache']) == 0, f'repaired snapshot did not survive restart: {stats}')
        match_trace(extended[0], repaired[0], 'append/repair')
        match_trace(extended[0], replay[0], 'append/repaired SSD')
        print('Corrupted KV rejected; shorter prefix, repair and fresh restart matched', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--draft', default='auto', help='local BF16 directory or auto')
    cli.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    cli.add_argument('--reference-bin', type=Path, help='optional older BQEngine build for target-only traces')
    cli.add_argument('--cache-step', type=int, default=0, help='checkpoint spacing in auto / all regression')
    cli.add_argument('--temperature', type=float, default=0.)
    cli.add_argument('--kv', choices=['bf16', 'fp32'], default='bf16')
    cli.add_argument('--activations', choices=['bf16', 'fp32'], default='fp32')
    cli.add_argument('--seed', type=int, default=42)
    cli.add_argument('--generate', type=int, default=48)
    cli.add_argument('--tokens', type=int, default=512)
    cli.add_argument('--context', type=int, default=8192)
    cli.add_argument('--case', choices=CASES, default='code')
    cli.add_argument('--cache-mib', type=int, default=1024, help='quota per cache tier')
    cli.add_argument('--memory', type=int, help='Metal budget (MiB)')
    cli.add_argument('--cache-only', action='store_true', help='test long-prompt reuse, not target-only equivalence')
    cli.add_argument('--check-corruption', action='store_true',
                     help='also damage a temporary extension page and verify fallback and repair')
    cli.add_argument('--history', action='store_true',
                     help='replace the normal inputs with greedy copy and changing-number probes')
    cli.add_argument('--single', action='store_true',
                     help='one cold prompt per mode, without the append and restart tests')
    cli.set_defaults(repo=None)
    a = cli.parse_args()
    configure_model(a)
    require(not a.history or not inkling(a), '--history checks Qwen4-specific copy heuristics')
    require(not a.cache_only or (not a.reference_bin and not a.cache_step),
            'use --reference-bin and --cache-step with target-only comparison, without --cache-only')
    require(not a.check_corruption or (a.cache_only and a.tokens >= 1024),
            '--check-corruption requires --cache-only and at least 1024 tokens')
    require(not a.history or (not a.cache_only and not a.cache_step and not a.temperature and a.generate >= 16),
            'history checks use greedy, at least 16 outputs and no intermediate snapshots')
    require(not a.single or (not a.cache_only and not a.history and not a.cache_step),
            'single checks use one cold prompt without checkpoints')
    print(f'model={a.model.name} binary_sha256={digest(a.bin.read_bytes())} '
          f'reference_sha256={digest(a.reference_bin.read_bytes()) if a.reference_bin else "self"} '
          f'case={"history" if a.history else a.case} tokens={"varied" if a.history else a.tokens} '
          f'generate={a.generate} context={a.context} '
          f'activations={a.activations} kv={a.kv} temperature={a.temperature} seed={a.seed} '
          f'memory_mib={a.memory} cache_mib={0 if a.single else a.cache_mib} cache_step={a.cache_step}', flush=True)
    with tempfile.TemporaryDirectory(prefix='bq-check-') as root:
        if a.history:
            return check_history(a, root)
        prompt = inputs(a)
        if a.single:
            require(a.generate > 1 and a.tokens + a.generate <= a.context, 'invalid token budget')
            return check_single(a, prompt)
        short = short_prompt(a)
        require(a.generate > 1 and a.tokens + len(short) + a.generate <= a.context, 'invalid token budget')
        prompts = [short, prompt, prompt + short, prompt]
        if a.cache_only:
            return check_cache(a, prompt, short, root)
        baseline = generate(a, prompts, 'off', root)
        require(baseline[1][0] == baseline[3][0], 'independent target requests differ')
        for mode in ('auto', 'all'):
            results = generate(a, prompts, mode, root)
            matches = 0
            for (ref, _), (actual, stats) in zip(baseline, results):
                match_trace(ref, actual, f'{mode} prompt={stats["prompt_tokens"]}')
                require(int(stats['invalid_cache']) == 0, f'unexpected invalid checkpoint: {stats}')
                matches += len(ref)
            require(sum(int(stats['trees']) for _, stats in results) > 0, 'no candidate tree exercised')
            require(any(int(s['accepted']) < int(s['proposed']) for _, s in results), 'no rejection exercised')
            if mode == 'auto':
                require(results[2][1]['cache'] == 'memory' and int(results[2][1]['cached_tokens']) == a.tokens, 'RAM extension not exercised')
                require(results[3][1]['cache'] == 'memory', 'missing exact prefix hit')
            else:
                require(results[1][1]['cache'] == 'ssd', 'missing restart hit')
            print(f'{mode}: {matches} target IDs and five-decimal logits matched', flush=True)


if __name__ == '__main__':
    main()
