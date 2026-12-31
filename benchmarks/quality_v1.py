#!/usr/bin/env python3
"""Compare two bench_ids builds on the repository's short, exact-answer questions."""

import argparse
import json
import subprocess as sp
import uuid
from pathlib import Path

import compare as base
import quality
from compare import require
from compare_v1 import process


def questions(a):
    prefix = quality.answer_prefix(a.family)
    for group, prompt, expected in quality.CASES:
        raw = sp.check_output([a.bin, 'tokenize', '--chat', '--model', a.model, '--prompt', prompt])
        ids = json.loads(raw.split(b'\n', 1)[0]) + prefix
        require(0 < len(ids) <= a.context - a.generate, 'invalid chat prompt length')
        yield dict(group=group, prompt=prompt, ids=ids, expected=expected)


def compare(a, inputs, salts):
    items = [dict(item) for item in inputs]
    hosts = ('bq', 'baseline')
    for name in hosts:
        with process(a, name) as (request, _, status):
            for item, salt in zip(items, salts):
                (row,), _ = request(a, item['ids'], [salt])
                require(row['prompt'] == len(item['ids']) and not row['cached'], 'wrong prompt or hit')
                answer = quality.answer_text(row['text'], a.family)
                item[name] = dict(
                    answer=answer,
                    confirmed_ids=row['confirmed_ids'],
                    passed=quality.grade(answer, row['output'], a.generate, item['expected']),
                )
            state = status()
            require(state['submitted'] == state['completed'] == len(items), 'incomplete run')
    same = sum(item['bq']['confirmed_ids'] == item['baseline']['confirmed_ids'] for item in items)
    lost = [i for i, r in enumerate(items, 1) if r['baseline']['passed'] and not r['bq']['passed']]
    summary = dict(groups=quality.scores(items, hosts), same_ids=same, regressions=lost)
    for name in hosts:
        summary[name] = sum(item[name]['passed'] for item in items)
    return dict(summary=summary, results=items)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--draft', type=Path, required=True)
    cli.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    cli.add_argument('--host', type=Path, default=Path('target/release/examples/bench_ids'))
    cli.add_argument('--baseline-host', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.set_defaults(repo=None, lanes=1, temperature=0., seed=42, context=9216, generate=48)
    a = cli.parse_args()
    base.configure_model(a)
    a.memory = 16384 if base.inkling(a) else 27648
    require(not a.host.samefile(a.baseline_host), 'expected two different executables')
    files = base.model_files(a.model, a.draft)
    tracked = files + [a.host, a.baseline_host, a.bin]
    before = [base.identity(f) for f in tracked]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    require(not a.out.exists(), 'output already exists')
    inputs = list(questions(a))
    salts = [uuid.uuid4().hex for _ in inputs]
    config = dict(
        family=a.family, context=a.context, generate=a.generate, memory_mib=a.memory, seed=a.seed,
        temperature=a.temperature, files=base.manifest(files, True), machine=base.machine(),
        host_hash=base.digest(a.host.read_bytes()), baseline_hash=base.digest(a.baseline_host.read_bytes()),
        tokenizer_hash=base.digest(a.bin.read_bytes()),
    )
    report = {'config': config}
    for mode in ('auto', 'all'):
        a.rows = mode
        report[mode] = compare(a, inputs, salts)
        require(before == [base.identity(f) for f in tracked], 'binary or model changed')
        print(a.family, mode, report[mode]['summary'], flush=True)
    with a.out.open('x') as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    require(not any(report[k]['summary']['regressions'] for k in ('auto', 'all')), 'lost correct answers')
    require(report['all']['summary']['same_ids'] == len(inputs), 'different fixed-row token sequences')


if __name__ == '__main__':
    main()
