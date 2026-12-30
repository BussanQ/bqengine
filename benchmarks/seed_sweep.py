#!/usr/bin/env python3
"""Sampling sensitivity diagnostic. One cold pair per seed, separate from fixed-seed benchmarks."""
import argparse
import json
from pathlib import Path
import shutil
import statistics as st
import subprocess
import tempfile
from types import SimpleNamespace

from compare import (check_kernel_layout, digest, identity, machine, manifest, model_files,
                     require, run_one, short_prompt)
from report import check_pair, read_pairs, verification_summary


SEEDS = list(range(1, 17))


def order(seed):
    return ['bq', 'splash'] if seed % 2 else ['splash', 'bq']


def summarize(config, reference, rows):
    require([r['seed'] for r in rows] == SEEDS and all(type(r['seed']) is int for r in rows),
            'missing, repeated or out-of-order seeds')
    layout = check_kernel_layout(reference['bq']['runtime'])
    for seed, pair in zip(SEEDS, rows):
        require(pair['order'] == order(seed), 'unexpected engine order')
        check_pair(config, pair, f'seed {seed}')
        require(check_kernel_layout(pair['bq']['runtime']) == layout, 'different BQEngine kernels')
    result = dict(pairs=len(rows),
                  same_text=sum(r['bq']['text_sha256'] == r['splash']['text_sha256'] for r in rows),
                  faster_decode=sum(r['bq']['decode_tok_s'] > r['splash']['decode_tok_s'] for r in rows))
    for name in ('bq', 'splash'):
        speeds = [r[name]['decode_tok_s'] for r in rows]
        result[name] = dict(verification_summary(rows, name), median=st.median(speeds),
                            minimum=min(speeds), maximum=max(speeds))
    return result


def measure(args, config, header):
    files = model_files(args.model, args.draft)
    original = [identity(f) for f in files]
    require(machine() == config['machine'] and manifest(files, True) == config['files'],
            'wrong machine or weight files')
    require(subprocess.check_output(['splash', '--version'], text=True).strip() == config['version'],
            'wrong Splash version')
    with tempfile.TemporaryDirectory(prefix='bq-seeds-') as tmp:
        a = SimpleNamespace(**config)
        a.model, a.draft = args.model, args.draft
        a.activations = config['activations']['bq']
        a.bin = Path(shutil.copy2(args.bin, Path(tmp) / 'bqengine'))
        require(digest(a.bin.read_bytes()) == config['binary_sha256'] and short_prompt(a) == config['prime_ids'],
                'binary or priming IDs differ from source')
        with args.out.open('x') as out:
            print(json.dumps(header), file=out)
            for seed in SEEDS:
                a.seed = seed
                pair = dict(seed=seed, order=order(seed))
                for name in pair['order']:
                    pair[name] = run_one(a, name, config['ids'])
                    require(original == [identity(f) for f in files], 'model files changed')
                print(json.dumps(pair, ensure_ascii=False), file=out, flush=True)
                print('seed', seed, *(round(pair[n]['decode_tok_s'], 2) for n in ('bq', 'splash')), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='complete sampling report with --record-text')
    parser.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--draft', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--out', type=Path, help='new diagnostic JSONL')
    action.add_argument('--check', type=Path, help='recheck a saved diagnostic offline')
    args = parser.parse_args()
    config, _, fixed = read_pairs(args.source)
    require(config['cache'] == 'cold' and config['temperature'] > 0 and config['record_text'],
            'expected cold sampling with --record-text')
    header = dict(diagnostic=True, source=args.source.name, source_sha256=digest(args.source.read_bytes()),
                  seeds=SEEDS)
    if args.out:
        require(args.model and args.draft and not args.out.exists(), 'provide weight paths and a new output path')
        measure(args, config, header)
    meta, *rows = map(json.loads, (args.out or args.check).read_text().splitlines())
    require(meta == header, 'wrong sampling source or seeds')
    print(json.dumps(summarize(config, fixed[0], rows), indent=2))


if __name__ == '__main__':
    main()
