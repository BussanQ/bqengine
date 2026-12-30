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
        if wave['name'] == 'bq':
            require(len(r['confirmed_ids']) == outputs and e['disk_cached_tokens'] == 0, 'bad BQ usage')


def verify(path):
    with path.open() as f:
        events = map(json.loads, f)
        c = next(events)['config']
        expected = [p.name for p in gguf_shards(Path(c['model']))] + ['model.safetensors', 'config.json']
        require([p['name'] for p in c['files']] == expected, 'missing model files')
        require(
            all(re.fullmatch('[0-9a-f]{64}', p['sha256']) for p in c['files']), 'missing weight hashes'
        )
        require(c['version'] == 'Splash 1.9.3' and c['rows'] in ('auto', 'all'), 'unexpected comparison')
        warm, per = c['warmups_per_block'], c['measurements_per_block']
        require(warm >= 3 and per >= 5 and c['blocks'] == 2, 'incomplete run or smoke test')
        cases = []
        for key, settings in c['cases'].items():
            require(tuple(settings) == CASES[key] and len(c['ids'][key]) == settings[1], 'bad prompt')
            cases.append(key)
            if key == 'code' and c['hot']:
                cases.append('code-hot')
        order = [c['first'], 'splash' if c['first'] == 'bq' else 'bq']
        records = []
        for block in range(c['blocks']):
            resumed = {}
            for engine in order:
                start = next(events)
                require((start['start'], start['block']) == (engine, block), 'unexpected process order')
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
                if engine == 'bq':
                    jobs = 1 + (warm + per) * len(cases) * c['lanes']
                    require(s['submitted'] == s['completed'] == jobs, 'incomplete BQ requests')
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
            require(resumed['bq'] == resumed['splash'], 'different restored prefix lengths')
            order.reverse()
        result = summary(records)
        require(same_summary(next(events)['summary'], result), 'incorrect summary')
        require(not any(True for _ in events), 'extra data')
        return c, records, result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('files', nargs='+', type=Path)
    args = cli.parse_args()
    identity = None
    ids = {}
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
        require(
            identity is None or identity == current, 'different machine, build, weights or precision'
        )
        identity = current
        for k, v in c['ids'].items():
            require(ids.setdefault(k, v) == v, 'different tokens for the same prompt')
        print(path, 'BQEngine / Splash')
        for case, data in report.items():
            print(f'{case}  equal {data["same_text"]}/{data["pairs"]}')
            for k in ('ttft_ms', 'total_ms', 'decode_tok_s', 'wave_ms', 'aggregate_tok_s'):
                b, s = (data[name][k] for name in ('bq', 'splash'))
                print(
                    f'  {k:17} {b["median"]:9.2f} / {s["median"]:9.2f} ({b["median"] / s["median"] - 1:+.2%})'
                    f'   p95 {b["p95"]:.2f} / {s["p95"]:.2f}   sd {b["sd"]:.2f} / {s["sd"]:.2f}'
                )
            times = []
            for name, field in (('bq', 'first_token_ms'), ('splash', 'ttft_ms')):
                times.append(
                    median(
                        x['engine'][field]
                        for w in records
                        if w['scenario'] == case and w['name'] == name and w['round'] >= 0
                        for x in w['lanes']
                    )
                )
            print(f'  engine TTFT ms     {times[0]:.2f} / {times[1]:.2f}')


if __name__ == '__main__':
    main()
