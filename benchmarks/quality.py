#!/usr/bin/env python3
"""Offline, exact-answer checks with identical chat IDs. No generated code is executed."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import uuid

from compare import (check_kernel_layout, configure_model, digest, engine, identity, inkling,
                     machine, manifest, model_files, require)


# Each task specifies an unambiguous output. Keep all cases and failures in the
# report. This small set is a regression check, not a general quality benchmark.
CASES = [
    ('zh', '资料：春季有45条记录，夏季有63条记录，秋季有58条记录。哪个季节记录最多？只回答两个汉字。', '夏季'),
    ('zh', '把“长江流经武汉”中的城市名提取出来。只输出城市名。', '武汉'),
    ('zh', '甲比乙早到，丙比甲早到，丁比乙晚到。从早到晚排列，直接输出四个汉字，不加空格或标点。', '丙甲乙丁'),
    ('en', 'Extract the code after green. Red: AX-19. Green: RP-73. Blue: FG-09. Output only the code.', 'RP-73'),
    ('en', 'Order the words kiwi, lemon, apple alphabetically. Use lowercase and join with slashes. No other text.', 'apple/kiwi/lemon'),
    ('en', 'Which of these is a palindrome: orbit, level, world? Reply with the single lowercase word only.', 'level'),
    ('code', 'What does Python print? Return just the number.\nprint(sum(i*i for i in range(6) if i % 2))', '35'),
    ('code', 'What does Python print? Output only the printed text.\nprint("abcdefghi"[1::3])', 'beh'),
    ('code', 'In Python, what is printed? Answer with only the integer.\nprint(len(set([2, 5, 2, 8, 8, 3])))', '4'),
    ('math', 'Calculate 17 * 23 - 8. Output only the integer.', '383'),
    ('math', '一辆车以每小时72千米的速度匀速行驶45分钟。行驶了多少千米？只输出数字。', '54'),
    ('math', 'A box has 3 blue balls and 5 red balls. Two balls are drawn without replacement. '
             'What is the probability of two blue balls? Reply only with a reduced fraction a/b.', '3/28'),
]


def answer_prefix(family):
    # Start a plain-text reply on both sides. Inkling can otherwise generate
    # a separate thinking frame even at effort 0. The completions endpoint
    # strips its markers and concatenates both fields, making it ungradable.
    return [200001, 200004] if family == 'Inkling-2-Mini' else []


def answer_text(text, family):
    if family == 'Inkling-2-Mini':
        return text.removesuffix('<|end_message|>')
    return text


def grade(text, count, limit, expected):
    require(0 < count <= limit, 'invalid number of confirmed output tokens')
    return count < limit and text.strip() == expected


def scores(items, names):
    totals = {}
    for group in sorted({item['group'] for item in items}):
        subset = [item for item in items if item['group'] == group]
        totals[group] = dict(cases=len(subset), **{name: sum(r[name]['passed'] for r in subset) for name in names})
    return totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', required=True, type=Path)
    cli.add_argument('--draft', required=True, type=Path)
    cli.add_argument('--bin', type=Path, default=Path('target/release/bqengine'))
    cli.add_argument('--repo', help='Splash API name (default from the GGUF architecture)')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--rows', choices=('auto', 'all'), default='all')
    cli.add_argument('--memory', type=int, default=27648)
    cli.add_argument('--activations', choices=('bf16', 'fp32'), default='bf16')
    cli.add_argument('--generate', type=int, default=48, help='per-answer token limit')
    cli.add_argument('--group', choices=sorted({group for group, _, _ in CASES}),
                     help='rerun just one group, keeping the same prompts and answers')
    cli.add_argument('--check-target', action='store_true',
                     help='also compare all confirmed BQEngine IDs with the draft disabled')
    cli.set_defaults(context=8192, cache='cold', temperature=0., seed=42)
    a = cli.parse_args()
    configure_model(a)
    require(1 < a.generate < a.context and a.memory > 0, 'invalid output or memory budget')
    version = sp.check_output(['splash', '--version'], text=True).strip()
    require(version == 'Splash 1.9.3', f'unexpected Splash version {version}')
    files = model_files(a.model, a.draft)
    before = [identity(f) for f in files]
    with tempfile.TemporaryDirectory(prefix='bq-quality-') as tmp, a.out.open('x') as out:
        a.bin = Path(shutil.copy2(a.bin, Path(tmp) / 'bqengine'))
        config = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
        config.update(version=version, machine=machine(), files=manifest(files, True), binary_sha256=digest(a.bin.read_bytes()),
                      activations={'bq': a.activations, 'splash': 'bf16'}, kv='bf16', state='fp32',
                      grading='exact after stripping surrounding whitespace; truncated answers fail')
        config['answer_prefix'] = answer_prefix(a.family)
        items = []
        for group, prompt, expected in CASES:
            if a.group and a.group != group:
                continue
            raw = sp.check_output([a.bin, 'tokenize', '--chat', '--model', a.model, '--prompt', prompt])
            ids = json.loads(raw.split(b'\n', 1)[0])
            ids += config['answer_prefix']
            require(0 < len(ids) <= a.context - a.generate, 'invalid chat prompt')
            items.append(dict(group=group, prompt=prompt, ids=ids, expected=expected))

        names = ('bq', 'splash', 'target') if a.check_target else ('bq', 'splash')
        runtime = {}
        for name in names:
            require(before == [identity(f) for f in files], 'model files changed')
            keep_ids = a.check_target and name != 'splash'
            with engine(a, 'bq' if name == 'target' else name, tmp,
                        target_only=name == 'target', keep_ids=keep_ids) as (request, settings):
                runtime[name] = settings
                if name == 'target':
                    require(check_kernel_layout(settings) == check_kernel_layout(runtime['bq']),
                            'different target kernels with DFlash2')
                for i, item in enumerate(items):
                    r = request(item['ids'], uuid.uuid4().hex)
                    require(r['prompt'] == len(item['ids']) and not r['cached'], 'wrong input or cache hit')
                    text = answer_text(r['text'], a.family)
                    passed = grade(text, r['output'], a.generate, item['expected'])
                    item[name] = dict(answer=text, output=r['output'], passed=passed)
                    if inkling(a):
                        item[name]['raw_text'] = r['text']
                    if keep_ids:
                        item[name]['confirmed_ids'] = r['confirmed_ids']
                    if name == 'target':
                        require(int(r['engine']['cycles']) == 0, 'target unexpectedly ran the draft')
                        require(item['bq'] == item['target'], f'item {i+1}: BQEngine differs from target')
                    print(f'{name:6} {i+1:2} {item["group"]:4} {"ok" if passed else "failed"} {r["text"]!r}', flush=True)
            require(before == [identity(f) for f in files], 'model files changed')
        summary = scores(items, names)
        json.dump(dict(config=config, runtime=runtime, results=items, summary=summary),
                  out, ensure_ascii=False, indent=2)
        print(json.dumps(summary))


if __name__ == '__main__':
    main()
