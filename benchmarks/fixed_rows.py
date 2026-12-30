#!/usr/bin/env python3
"""Check an Inkling or Qwen4 fixed-tree diagnostic offline. No tokens are generated here."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from compare import digest, require
from report import read_pairs


# The first generation of these diagnostics recorded only Inkling.
def vocabulary(data):
    sizes = {'Inkling-2-Mini': 200058, 'Qwen4-35B-A3B': 248320}
    family = data.get('family', 'Inkling-2-Mini')
    require(family in sizes, 'unsupported replay family')
    return sizes[family]


def retained_tokens(inputs, start, vocab=200058):
    """Verify the recorded tree, mask and next position before using its timings."""
    prefix = []
    for i, step in enumerate(inputs):
        tokens, parents, kept = (step[key] for key in ('tokens', 'parents', 'retained_rows'))
        require(step['origin'] == start + len(prefix), f'tree {i}: wrong history length')
        require(len(tokens) == len(parents) == 8 and all(type(x) is int and 0 <= x < vocab for x in tokens),
                f'tree {i}: expected eight valid token IDs')
        require(all(type(x) is int for x in parents + kept) and parents[0] == 0
                and all(0 <= p < j for j, p in enumerate(parents) if j),
                f'tree {i}: invalid parent')
        require(kept and kept[0] == 0 and all(0 < b < 8 and parents[b] == a for a, b in zip(kept, kept[1:])),
                f'tree {i}: retained rows are not a single path')
        prefix.extend(tokens[j] for j in kept)
    return prefix


def summarize(data):
    warm, runs, rounds = data['warmup'], data['runs'], data['rounds']
    require(warm >= 3 and runs >= 10 and [x['round'] for x in rounds] == list(range(-warm, runs)),
            'incomplete fixed-tree measurements')
    methods = tuple(data['release_sha256']) + ('splash',)
    require(len(set(methods)) == len(methods) and set(methods) <= data['diagnostic_sha256'].keys(),
            'missing or ambiguous diagnostic build')
    require(all(sorted(row['order']) == sorted(methods) for row in rounds), 'missing engine in round')
    require(all(re.fullmatch('[a-f0-9]{64}', sha)
                for group in ('release_sha256', 'diagnostic_sha256') for sha in data[group].values()),
            'invalid binary digest')
    result = {}
    for method in methods:
        rows = [r[method] for r in rounds]
        if method != 'splash':
            hashes = {r['prediction_digest'] for r in rows}
            require(len(hashes) == 1 and re.fullmatch('[a-f0-9]{64}', next(iter(hashes))),
                    f'{method}: inconsistent predictions during replay')
        series = dict(draft_ms=[], target_ms=[], gpu_ms=[])
        for i, row in enumerate(rows):
            draft, target = row['draft_ms'], row['target_ms']
            require(len(draft) == len(target) == len(data['inputs'])
                    and all(math.isfinite(v) and v > 0 for v in draft + target),
                    f'{method}: wrong timing count or invalid duration')
            if i >= warm:
                series['draft_ms'].append(statistics.mean(draft))
                series['target_ms'].append(statistics.mean(target))
                series['gpu_ms'].append(statistics.mean(x + y for x, y in zip(draft, target)))
        result[method] = {k: dict(median=round(statistics.median(v), 6), min=round(min(v), 6),
                                  max=round(max(v), 6), stdev=round(statistics.stdev(v), 6))
                          for k, v in series.items()}
    return result


def prediction_differences(data):
    """Compare predictions at the recorded history, never feed them back into it."""
    trees = data['inputs']
    prefix, tokens = data['confirmed_prefix'], data['splash_output']
    require(len(prefix) < len(tokens) and tokens[:len(prefix)] == prefix, 'wrong reference continuation')
    require(data['target_predictions'].keys() == data['release_sha256'].keys(), 'missing predictions')
    vocab = vocabulary(data)
    require(all(type(token) is int and 0 <= token < vocab for token in tokens), 'invalid Splash token')
    differences = {}
    for name, predictions in data['target_predictions'].items():
        require(len(trees) == len(predictions)
                and all(len(row) == 8 and all(type(x) is int and 0 <= x < vocab for x in row)
                        for row in predictions), f'{name}: expected eight predictions per tree')
        trace = [[tree['origin'], row] for tree, row in zip(trees, predictions)]
        sha = digest(json.dumps(trace, separators=(',', ':')).encode())
        require(all(r[name]['prediction_digest'] == sha for r in data['rounds']),
                f'{name}: prediction digest differs from trace')
        forced = [row[i] for tree, row in zip(trees, predictions) for i in tree['retained_rows']]
        # The prompt predicts the first anchor. Each retained row predicts the following token.
        differences[name] = [j for j, (a, b) in enumerate(zip(forced, tokens[1:]), 2) if a != b]
    return differences


def check(path):
    data = json.loads(path.read_text())
    pairs = path.parent.parent / 'code-512-all-cold.jsonl'
    config, _, _ = read_pairs(pairs)
    engines = ['baseline', 'prior', 'tiled', 'splash']
    require(set(data['release_sha256']) == set(engines[:-1])
            and {'tree_capture', 'splash_metallib'} <= data['diagnostic_sha256'].keys(),
            'expected three BQEngine builds and a separate Splash capture')
    require(data['warmup'] == config['warmup'] and data['runs'] == config['runs']
            and data['prompt_file'] == '../' + pairs.name, 'wrong source or run count')
    require(data['release_sha256']['tiled'] == config['binary_sha256'] and data['model'] == config['target']
            and config['family'] == data.get('family', 'Inkling-2-Mini') and config['rows'] == 'all'
            and config['cache'] == 'cold' and config['tokens'] == 512 and config['generate'] == 64
            and config['temperature'] == 0, 'wrong source workload')
    # Rotate who starts. Reverse each second block to also change neighbours.
    for i, row in enumerate(data['rounds']):
        offset = i % len(engines)
        order = engines[offset:] + engines[:offset]
        if (i // len(engines)) % 2:
            order.reverse()
        require(row['order'] == order, f'wrong execution order in run {i}')
    prompt = (' '.join(map(str, config['ids'])) + '\n').encode()
    require(digest(prompt) == data['prompt_sha256'] and digest(pairs.read_bytes()) == data['source_sha256'],
            'source input or report changed')
    require(len(data['inputs']) == 12, 'expected the first twelve full-width cycles')
    retained = retained_tokens(data['inputs'], len(config['ids']), vocabulary(data))
    require(retained == data['confirmed_prefix'] and len(data['splash_output']) == config['generate'],
            'wrong confirmed prefix')
    prediction_differences(data)
    result = summarize(data)
    require(data['summary'] == result, 'fixed-tree summary differs from measurements')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    data = check(parser.parse_args().path)
    print('12 x 8 rows per run, GPU ms per cycle')
    print('engine           target      draft        sum')
    for name, row in data.items():
        print(f"{name:12}" + ''.join(f"{row[k]['median']:11.3f}" for k in ('target_ms', 'draft_ms', 'gpu_ms')))


if __name__ == '__main__':
    main()
