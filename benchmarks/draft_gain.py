#!/usr/bin/env python3
"""Isolate DFlash2 in BQEngine on a recorded cold prompt. No Splash timing is reused."""
import argparse
import json
import math
from pathlib import Path
import shutil
import statistics as st
import tempfile

from compare import check_kernel_layout, digest, engine, identity, machine, manifest, model_files, require
from report import read_report


def summarize(config, rows):
    warm, runs = config['warmup'], config['runs']
    require(config['cache'] == 'cold' and warm >= 3 and runs >= 10 and len(rows) == warm + runs,
            'expected complete cold runs')
    for i, pair in enumerate(rows, -warm):
        require(pair['round'] == i, 'wrong round')
        for mode in ('off', 'on'):
            r = pair[mode]
            settings, stats = r['runtime'], r['engine']
            require(check_kernel_layout(settings) == check_kernel_layout(pair['off']['runtime']),
                    'different target kernels with DFlash2')
            require(settings['draft'] == ('off' if mode == 'off' else 'dflash2-bf16')
                    and (int(stats['cycles']) == 0 if mode == 'off' else int(stats['cycles']) > 0),
                    'wrong verification path')
            if 'target_passes' in stats:
                calls, cycles = int(stats['target_passes']), int(stats['cycles'])
                require(calls == config['generate'] - 1 if mode == 'off' else cycles <= calls <= cycles + 1,
                        'wrong number of target passes')
            require(settings['activations'] == config['activations']['bq']
                    and settings['kv'] == config['kv'] and settings['state'] == config['state']
                    and settings['verify_rows'] == config['rows']
                    and int(settings['max_context']) == config['context']
                    and int(settings['metal_limit_bytes']) == config['memory'] << 20
                    and 0 < int(stats['metal_peak_bytes']) <= config['memory'] << 20, 'configuration differs')
            require(r['prompt'] == config['tokens'] and r['cached'] == 0 and r['source'] == 'miss'
                    and r['output'] == len(r['confirmed_ids']) == config['generate']
                    and int(stats['output_tokens']) == r['output'] and not int(stats['invalid_cache']),
                    'invalid counts or unintended cache reuse')
            require(0 < r['ttft_ms'] < r['total_ms'] and math.isclose(
                r['decode_tok_s'], 1000 * (r['output'] - 1) / (r['total_ms'] - r['ttft_ms']), rel_tol=1e-8),
                'invalid timing')
        for key in ('confirmed_ids', 'text_sha256'):
            require(pair['off'][key] == pair['on'][key], f'round {i}: {key} changed with DFlash2')
    results = {}
    for mode in ('off', 'on'):
        metrics = results[mode] = {}
        for metric in ('ttft_ms', 'decode_tok_s', 'total_ms'):
            values = sorted(pair[mode][metric] for pair in rows[warm:])
            metrics[metric] = dict(median=st.median(values), p95=values[math.ceil(0.95*runs)-1],
                                   stdev=st.stdev(values))
    results['decode_speedup'] = results['on']['decode_tok_s']['median'] / results['off']['decode_tok_s']['median']
    return results


def measure(args, config):
    files = model_files(args.model, args.draft)
    before = [identity(f) for f in files]
    require(manifest(files, True) == config['files'] and machine() == config['machine'],
            'wrong weight files or machine')
    rows = []
    with tempfile.TemporaryDirectory(prefix='bq-draft-') as tmp:
        args.bin = Path(shutil.copy2(args.bin, Path(tmp)/'bqengine'))
        require(digest(args.bin.read_bytes()) == config['binary_sha256'], 'binary differs from source report')
        for key in ('family', 'memory', 'context', 'rows', 'generate', 'cache', 'temperature', 'seed'):
            setattr(args, key, config[key])
        args.activations = config['activations']['bq']
        for i in range(-config['warmup'], config['runs']):
            pair = {'round': i}
            for mode in (('on', 'off') if i % 2 else ('off', 'on')):
                with engine(args, 'bq', tmp, target_only=mode == 'off', keep_ids=True) as (request, settings):
                    request(config['prime_ids'], '')
                    result = request(config['ids'], '')
                require([identity(f) for f in files] == before, 'model files changed')
                result.pop('text')
                pair[mode] = dict(result, runtime=settings)
            print(i, 'off', round(pair['off']['decode_tok_s'], 2), 'on', round(pair['on']['decode_tok_s'], 2), flush=True)
            rows.append(pair)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='complete paired report with the desired input and configuration')
    cli.add_argument('--model', type=Path)
    cli.add_argument('--draft', type=Path)
    cli.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--out', type=Path, help='new JSON file for the independent on/off measurements')
    action.add_argument('--check', type=Path, help='recheck a saved JSON file offline')
    args = cli.parse_args()
    c, _ = read_report(args.source)
    require(c['cache'] == 'cold' and 'prime_ids' in c, 'provide a cold report with priming IDs')
    sha = digest(args.source.read_bytes())
    if args.check:
        data = json.loads(args.check.read_text())
        require(data['source_sha256'] == sha, 'source report changed')
        summary = summarize(c, data['pairs'])
        require(data['summary'] == summary, 'incorrect on/off summary')
    else:
        require(args.model and args.draft and not args.out.exists(), 'provide both weight paths and a new output path')
        rows = measure(args, c)
        summary = summarize(c, rows)
        with args.out.open('x') as f:
            json.dump(dict(source_sha256=sha, source=args.source.name, pairs=rows, summary=summary), f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
