#!/usr/bin/env python3
"""Recompute compare_v1 results offline. No model, GPU, or Splash required."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from compare import digest, gguf_shards, require
from compare_v1 import CASES, summary


def same_summary(saved, computed):
    if not isinstance(computed, dict):
        return saved == computed
    if not isinstance(saved, dict) or saved.keys() != computed.keys():
        return False
    for key, value in computed.items():
        if key == 'sd':
            # Python 3.9 rounds variance before taking the square root. Newer
            # statistics.stdev versions can differ in the last binary digit.
            if not math.isclose(saved[key], value, rel_tol=0, abs_tol=math.ulp(value)):
                return False
        elif not same_summary(saved[key], value):
            return False
    return True


def check_wave(wave, config):
    hot = wave['scenario'].endswith('-hot')
    key = wave['scenario'].removesuffix('-hot')
    _, inputs, outputs, _, _ = config['cases'][key]
    lanes = wave['lanes']
    require(len(lanes) == config['lanes'], 'incomplete wave')
    wall = wave['wave_ms']
    require(math.isclose(wave['aggregate_tok_s'], 1000 * outputs * len(lanes) / wall), 'bad wave rate')
    for r in lanes:
        first, total = r['ttft_ms'], r['total_ms']
        require(0 < first < total <= wall, 'invalid timeline')
        require(r['prompt'] == inputs and r['output'] == outputs, 'unexpected input/output length')
        require(0 <= r['cached'] <= inputs and bool(r['cached']) == hot, 'unexpected prefix usage')
        require(
            math.isclose(r['decode_tok_s'], 1000 * (outputs - 1) / (total - first)), 'bad decode rate'
        )
        require(
            math.isclose(r['prefill_tok_s'], 1000 * (inputs - r['cached']) / first), 'bad prompt rate'
        )
        require(digest(r['text'].encode()) == r['text_sha256'], 'bad text digest')
        e = r['engine']
        require(
            e['cycles'] > 0
            and e['drafted_tokens'] > 0
            and 0 <= e['accepted_draft_tokens'] <= min(outputs, e['drafted_tokens']),
            'bad draft counts',
        )
        if wave['name'] in ('bq', 'baseline'):
            require(len(r['confirmed_ids']) == outputs and e['disk_cached_tokens'] == 0, 'bad BQ usage')


def verify(path):
    with path.open() as f:
        events = map(json.loads, f)
        c = next(events)['config']
        require(re.fullmatch('[0-9a-f]{64}', c['host_hash']), 'invalid BQ host hash')
        expected = [p.name for p in gguf_shards(Path(c['model']))] + ['model.safetensors', 'config.json']
        require([p['name'] for p in c['files']] == expected, 'missing model files')
        require(
            all(re.fullmatch('[0-9a-f]{64}', p['sha256']) for p in c['files']), 'missing weight hashes'
        )
        other = 'baseline' if 'baseline_hash' in c else 'splash'
        if other == 'baseline':
            require(
                c['version'] == 'bench_ids'
                and re.fullmatch('[0-9a-f]{64}', c['baseline_hash']),
                'invalid baseline',
            )
        else:
            require(c['version'] == 'Splash 1.9.3', 'unexpected Splash version')
        require(c['rows'] in ('auto', 'all') and c['first'] in ('bq', other), 'unexpected comparison')
        warm, per = c['warmups_per_block'], c['measurements_per_block']
        require(warm >= 3 and per >= 5 and c['blocks'] == 2, 'incomplete run or smoke test')
        cases = []
        for key, settings in c['cases'].items():
            require(tuple(settings) == CASES[key] and len(c['ids'][key]) == settings[1], 'bad prompt')
            cases.append(key)
            if key == 'code' and c['hot']:
                cases.append('code-hot')
        order = [c['first'], other if c['first'] == 'bq' else 'bq']
        records = []
        for block in range(c['blocks']):
            resumed = {}
            for engine in order:
                start = next(events)
                require((start['start'], start['block']) == (engine, block), 'unexpected process order')
                if engine in ('bq', 'baseline'):
                    ready = start['ready']
                    require(
                        ready['context'] == c['context']
                        and ready['lanes'] == c['lanes']
                        and ready['memory_budget'] == c['memory_mib'] << 20
                        and ready['load_s'] > 0,
                        'unexpected BQ configuration',
                    )
                for i in range(-warm, per):
                    for case in cases:
                        w = next(events)
                        require(
                            (w['name'], w['block'], w['round'], w['scenario'])
                            == (engine, block, i if i < 0 else block * per + i, case),
                            'unexpected sample',
                        )
                        check_wave(w, c)
                        records.append(w)
                end = next(events)
                require((end['stop'], end['block']) == (engine, block), 'missing status')
                s = end['status']
                require(s['lanes'] == c['lanes'] and s['context'] == c['context'], 'wrong runtime shape')
                if engine in ('bq', 'baseline'):
                    jobs = 1 + (warm + per) * len(cases) * c['lanes']
                    require(
                        s['submitted'] == s['completed'] == jobs
                        and not (s['failed'] or s['cancelled'] or s['timeouts']),
                        'incomplete BQ requests',
                    )
                    # Usage.cached_tokens also includes deduplicated KV beyond
                    # the resume point. Compare only the restored prefix.
                    resumed[engine] = s['reused_tokens']
                else:
                    resumed[engine] = sum(
                        r['cached']
                        for w in records
                        if w['name'] == engine and w['block'] == block
                        for r in w['lanes']
                    )
            require(resumed['bq'] == resumed[other], 'different restored prefix lengths')
            order.reverse()
        result = summary(records, other)
        require(same_summary(next(events)['summary'], result), 'incorrect summary')
        require(not any(True for _ in events), 'extra data')
        return c, records, result


def parity_differences(records, case):
    """Describe mismatched measured pairs without printing the generated content."""
    pairs = {}
    for wave in records:
        if wave['scenario'] == case and wave['round'] >= 0:
            for i, row in enumerate(wave['lanes']):
                pairs.setdefault((wave['round'], i), {})[wave['name']] = row
    for (n, lane), pair in sorted(pairs.items()):
        a, b = pair['bq'], pair['baseline']
        changed = [k for k in ('text_sha256', 'cached') if a[k] != b[k]]
        for k in ('cycles', 'drafted_tokens', 'accepted_draft_tokens'):
            if a['engine'][k] != b['engine'][k]:
                changed.append(k)
        if a['confirmed_ids'] != b['confirmed_ids']:
            # check_wave has already validated both output lengths.
            offset = next(
                j for j, (x, y) in enumerate(zip(a['confirmed_ids'], b['confirmed_ids'])) if x != y
            )
            changed.append(f'confirmed_ids[{offset}]')
        if changed:
            yield f'round {n} lane {lane} differs in {", ".join(changed)}'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('files', nargs='+', type=Path)
    cli.add_argument(
        '--require-fixed-parity',
        action='store_true',
        help='require identical IDs, text, cache usage and draft counts for --baseline-host --rows all',
    )
    cli.add_argument(
        '--min-rate-ratio',
        type=float,
        help='minimum BQ / reference median rate for every case (single decode or batch throughput)',
    )
    args = cli.parse_args()
    if args.min_rate_ratio is not None and not (
        math.isfinite(args.min_rate_ratio) and args.min_rate_ratio > 0
    ):
        cli.error('--min-rate-ratio must be finite and positive')
    identity = None
    ids = {}
    failures = []
    fixed = False
    for path in args.files:
        c, records, report = verify(path)
        current = [
            c[k]
            for k in (
                'machine',
                'files',
                'host_hash',
                'cli_version',
                'kv',
                'activations',
                'state',
                'cached_states',
                'ple_mib',
                'ple_file_cache',
                'ssd_mib',
            )
        ]
        current.append(c.get('baseline_hash'))
        require(
            identity is None or identity == current, 'different machine, build, weights or precision'
        )
        identity = current
        for k, v in c['ids'].items():
            require(ids.setdefault(k, v) == v, 'different tokens for the same prompt')
        other = 'baseline' if 'baseline_hash' in c else 'splash'
        rate = 'decode_tok_s' if c['lanes'] == 1 else 'aggregate_tok_s'
        print(path, 'BQEngine /', other)
        for case, data in report.items():
            print(f'{case}  equal {data["same_text"]}/{data["pairs"]}')
            if 'same_ids' in data:
                print(f'  same token IDs {data["same_ids"]}/{data["pairs"]}')
                if c['rows'] == 'all':
                    fixed = True
                    differences = list(parity_differences(records, case))
                    print(f'  same output and work {data["pairs"] - len(differences)}/{data["pairs"]}')
                    if args.require_fixed_parity:
                        failures.extend(f'{path} {case} {diff}' for diff in differences)
            ratio = data['bq'][rate]['median'] / data[other][rate]['median']
            if args.min_rate_ratio is not None and ratio < args.min_rate_ratio:
                failures.append(f'{path} {case} {rate} ratio {ratio:.5f} < {args.min_rate_ratio}')
            for k in (
                'ttft_ms',
                'total_ms',
                'decode_tok_s',
                'wave_ms',
                'aggregate_tok_s',
                'cycles',
                'ms_per_cycle',
            ):
                b, s = (data[name][k] for name in ('bq', other))
                print(
                    f'  {k:17} {b["median"]:9.2f} / {s["median"]:9.2f} ({b["median"] / s["median"] - 1:+.2%})'
                    f'   p95 {b["p95"]:.2f} / {s["p95"]:.2f}   sd {b["sd"]:.2f} / {s["sd"]:.2f}'
                )
            b, s = data['bq'], data[other]
            print(f'  draft acceptance   {b["acceptance"]:.2%} / {s["acceptance"]:.2%}')
            print(
                f'  accepted per cycle {b["accepted_per_cycle"]:.2f} / {s["accepted_per_cycle"]:.2f}'
            )
            times = []
            for name in ('bq', other):
                field = 'ttft_ms' if name == 'splash' else 'first_token_ms'
                times.append(
                    median(
                        x['engine'][field]
                        for w in records
                        if w['scenario'] == case and w['name'] == name and w['round'] >= 0
                        for x in w['lanes']
                    )
                )
            print(f'  engine TTFT ms     {times[0]:.2f} / {times[1]:.2f}')
    if args.require_fixed_parity and not fixed:
        failures.append('no fixed-row bench_ids comparison provided')
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__ == '__main__':
    main()
