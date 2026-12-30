#!/usr/bin/env python3
"""Recheck 3+10 JSONL pairs and exact-answer JSON files offline. Never pool scenarios."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from compare import cache_seed, check_kernel_layout, digest, gguf_shards, require, summarize
from quality import CASES, answer_prefix, answer_text, grade, scores


def check_identity(c, path):
    files = c['files']
    require(len(files) >= 3 and all(re.fullmatch('[0-9a-f]{64}', f['sha256'])
                                    and f['bytes'] > 0 for f in files)
            and re.fullmatch('[0-9a-f]{64}', c['binary_sha256']),
            f'{path}: missing model identity')
    target = c.get('target', files[0]['name'])
    expected = [f.name for f in gguf_shards(Path(target))] + ['model.safetensors', 'config.json']
    require([f['name'] for f in files] == expected and files[-2]['bytes'] == c.get('draft_bytes', files[-2]['bytes']),
            f'{path}: missing shard or inconsistent draft')
    require(c['version'] == 'Splash 1.9.3' and c['activations']['splash'] == 'bf16'
            and c['activations']['bq'] in ('bf16', 'fp32') and c['kv'] == 'bf16' and c['state'] == 'fp32'
            and c['rows'] in ('auto', 'all'), f'{path}: unexpected engine settings')


def same_build(reference, c, path):
    for field in ('machine', 'version', 'repo', 'files', 'binary_sha256', 'activations', 'kv', 'state'):
        require(c[field] == reference[field], f'{path}: cannot combine reports with different {field}')


def read_quality(path):
    data = json.loads(path.read_text())
    c, items = data['config'], data['results']
    check_identity(c, path)
    require(c['cache'] == 'cold' and c['temperature'] == 0, f'{path}: expected cold greedy answers')
    cases = [case for case in CASES if not c.get('group') or case[0] == c['group']]
    require(cases and [(r['group'], r['prompt'], r['expected']) for r in items] == cases,
            f'{path}: incomplete or changed answer set')
    names = ('bq', 'splash', 'target') if c.get('check_target') else ('bq', 'splash')
    if 'runtime' in data:
        runtime = data['runtime']
        require(set(runtime) == set(names), f'{path}: incomplete answer runtime settings')
        for name in set(names) - {'splash'}:
            settings = runtime[name]
            require(settings['draft'] == ('off' if name == 'target' else 'dflash2-bf16')
                    and settings['activations'] == c['activations']['bq']
                    and settings['kv'] == c['kv'] and settings['state'] == c['state']
                    and settings.get('family', 'Qwen4-35B-A3B') == c.get('family', 'Qwen4-35B-A3B')
                    and check_kernel_layout(settings) == check_kernel_layout(runtime['bq']),
                    f'{path}: wrong {name} answer runtime settings')
    prefix = answer_prefix(c.get('family'))
    require(c.get('answer_prefix', []) == prefix, f'{path}: wrong answer prefix')
    for i, item in enumerate(items, 1):
        if prefix:
            require(item['ids'][-len(prefix):] == prefix, f'{path}: missing answer prefix')
        require(0 < len(item['ids']) <= c['context'] - c['generate'], f'{path} item {i}: invalid input length')
        for name in names:
            r = item[name]
            if prefix:
                require(answer_text(r['raw_text'], c['family']) == r['answer'], f'{path}: mismatched raw text')
            passed = grade(r['answer'], r['output'], c['generate'], item['expected'])
            require(r['passed'] is passed, f'{path} item {i}: wrong {name} grade')
        if c.get('check_target'):
            bq = item['bq']
            require(bq == item['target'] and len(bq['confirmed_ids']) == bq['output'],
                    f'{path} item {i}: target mismatch')
    summary = scores(items, names)
    require(data['summary'] == summary, f'{path}: grade totals differ')
    return c, summary


def draft_counts(row, name):
    e = row['engine']
    accepted, proposed = (('accepted', 'proposed') if name == 'bq'
                          else ('accepted_draft_tokens', 'drafted_tokens'))
    return int(e['cycles']), int(e[accepted]), int(e[proposed])


def verification_summary(measured, name):
    """Use the client interval after first token. The engines can count cycles differently."""
    cycles, accepted, proposed = zip(*(draft_counts(pair[name], name) for pair in measured))
    cost = median((pair[name]['total_ms'] - pair[name]['ttft_ms']) / count
                  for pair, count in zip(measured, cycles))
    result = dict(cycles=median(cycles), accepted=median(accepted), proposed=median(proposed), cycle_ms=cost)
    if name == 'bq' and any('target_passes' in pair[name]['engine'] for pair in measured):
        calls = [int(pair[name]['engine'].get('target_passes', -1)) for pair in measured]
        require(all(0 <= n - c <= 1 for n, c in zip(calls, cycles)), 'invalid target pass count')
        result['target_passes'] = median(calls)
        result['target_pass_ms'] = median((pair[name]['total_ms'] - pair[name]['ttft_ms']) / n
                                          for pair, n in zip(measured, calls))
    return result


def check_runtime(config, row, name, where):
    runtime, engine = row['runtime'], row['engine']
    require(int(runtime['max_context']) == config['context'] and runtime['verify_rows'] == config['rows'],
            f'{where}: inconsistent context or verification mode')
    require(runtime['kv'] == config['kv'] and runtime['state'] == config['state'],
            f'{where}: inconsistent precision')
    limit = runtime['metal_limit_bytes' if name == 'bq' else 'memory_limit_bytes']
    cycles, accepted, proposed = draft_counts(row, name)
    require(int(limit) == config['memory'] << 20 and cycles > 0,
            f'{where}: wrong budget or missing verification cycles')
    require(0 <= accepted <= min(proposed, row['output']), f'{where}: invalid draft counts')
    require(row['process_peak_bytes'] == max(runtime['process_peaks']) > 0, f'{where}: process peak')
    family = config.get('family')
    inkling = family == 'Inkling-2-Mini'
    if family:
        require(runtime['activations'] == config['activations'][name], f'{where}: wrong activations')
        if name == 'bq':
            require(runtime['family'] == family, f'{where}: wrong model')
        elif inkling:
            require(runtime['attention_layers'] == 48, f'{where}: wrong Inkling layer visits')
    if name == 'bq':
        check_kernel_layout(runtime)
        if 'target_passes' in engine:
            require(cycles <= int(engine['target_passes']) <= min(cycles + 1, row['output'] - 1),
                    f'{where}: invalid target pass count')
        if 'write_behind_ms' in engine or 'write_wait_ms' in engine:
            times = [float(engine.get(key, -1)) for key in ('write_behind_ms', 'write_wait_ms')]
            require(all(0 <= t <= row['total_ms'] for t in times), f'{where}: invalid SSD timing')
            if any(times):
                require(config['cache'] == 'ssd' and row['cached'] < row['prompt'] and int(engine['snapshots']) > 0,
                        f'{where}: unexpected background write')
        require(int(runtime['ple_bytes']) == (0 if inkling else 32 << 20), f'{where}: wrong PLE budget')
        require(runtime['activations'] == config['activations'][name] and runtime['draft'] == 'dflash2-bf16',
                f'{where}: wrong activations or draft')
        require(int(engine['invalid_cache']) == 0 and int(engine['cached_tokens']) == row['cached']
                and engine['cache'] == row['source'], f'{where}: invalid cache record')
        require(int(engine['output_tokens']) == row['output'] and int(engine['prompt_tokens']) == row['prompt'],
                f'{where}: stream and engine counts differ')
        require(int(engine['metal_peak_bytes']) == row['engine_peak_bytes'], f'{where}: Metal peak')
    else:
        ple = runtime['ple_bytes']
        require(ple == 0 if inkling else (32 << 20) - 512 < ple <= 32 << 20, f'{where}: wrong PLE budget')
        require(runtime['draft_resident_bytes'] > 0 and runtime['peak_bytes'] == row['engine_peak_bytes'],
                f'{where}: missing draft or inconsistent engine peak')
        if config['cache'] == 'ssd':
            require(0 < runtime['disk_limit_bytes'] <= config['cache_mib'] << 20
                    and runtime['reused_disk_tokens'] >= row['cached'] and runtime['disk_read_bytes'] > 0,
                    f'{where}: no evidence of disk reuse')
        else:
            require(not runtime['disk_limit_bytes'], f'{where}: unexpected disk cache')


def check_pair(c, pair, label):
    for name in ('bq', 'splash'):
        row = pair[name]
        where = f'{label} {name}'
        require(row['prompt'] == c['tokens'] and row['output'] == c['generate'] >= 3,
                f'{where}: wrong token counts')
        check_runtime(c, row, name, where)
        if c['record_text']:
            require(digest(row['text'].encode()) == row['text_sha256'], f'{where}: wrong text hash')
        expected = {'cold': ['miss'], 'hot': ['memory'], 'ssd': ['disk', 'ssd']}[c['cache']]
        require(row['source'] in expected and 0 <= row['cached'] <= c['tokens']
                and (row['cached'] == 0) == (c['cache'] == 'cold'), f'{where}: wrong cache state')
        if 'cache_prefix_tokens' in c:
            require(row['cached'] == c['cache_prefix_tokens'], f'{where}: wrong cached prefix length')
        require(0 < row['ttft_ms'] < row['total_ms'] and 0 < row['engine_peak_bytes'] <= c['memory'] << 20,
                f'{where}: invalid timing or memory')
        require(math.isclose(row['decode_tok_s'], 1000 * (row['output'] - 1) /
                             (row['total_ms'] - row['ttft_ms']), rel_tol=1e-8), f'{where}: decode rate')
        require(math.isclose(row['prefill_tok_s'], 1000 * (row['prompt'] - row['cached']) /
                             row['ttft_ms'], rel_tol=1e-8), f'{where}: prefill rate')


def read_pairs(path):
    with path.open() as f:
        lines = [json.loads(line) for line in f]
    require(len(lines) >= 15 and 'config' in lines[0] and 'summary' in lines[-1],
            f'{path}: not a complete 3+10 report')
    c = lines[0]['config']
    check_identity(c, path)
    if 'cache_prefix_tokens' in c or 'cache_seed_ids' in c:
        prefix = c.get('cache_prefix_tokens')
        require(prefix is not None and cache_seed(c['ids'], prefix, c['cache']) == c.get('cache_seed_ids'),
                f'{path}: inconsistent cache seed')
    require(c['weights'] == 'original' and not c['smoke'] and c['warmup'] >= 3 and c['runs'] >= 10,
            f'{path}: diagnostic or insufficient measurements')
    require(len(c['ids']) == c['tokens'] and len(lines) == 2 + c['warmup'] + c['runs'],
            f'{path}: unexpected prompt or sample count')
    require(0 < c['tokens'] <= c['context'] - c['generate'] and 0 <= c['temperature'] <= 100,
            f'{path}: invalid context or temperature')
    measured = []
    for i, pair in enumerate(lines[1:-1], -c['warmup']):
        require(pair['round'] == i and pair['warmup'] == (i < 0), f'{path}: wrong round {i}')
        check_pair(c, pair, f'{path} round {i}')
        if i >= 0:
            measured.append(pair)
    require(len({check_kernel_layout(p['bq']['runtime']) for p in lines[1:-1]}) == 1,
            f'{path}: BQEngine kernels changed between rounds')
    require(len({'target_passes' in p['bq']['engine'] for p in lines[1:-1]}) == 1,
            f'{path}: incomplete target pass counts')
    summary = summarize(measured)
    require(summary == lines[-1]['summary'], f'{path}: summary differs from measurements')
    return c, summary, measured


def read_report(path):
    c, summary, _ = read_pairs(path)
    return c, summary


def compare_builds(before, after):
    """Compare the same workload across builds. Keep changes in verification work visible."""
    old, old_summary, old_rows = before
    new, new_summary, new_rows = after
    for key in sorted((old.keys() | new.keys()) - {'binary_sha256', 'started_utc'}):
        require(key in old and key in new and old[key] == new[key], f'baseline differs in {key}')
    require(len(old_rows) == len(new_rows) > 0, 'baseline round count differs')
    a = verification_summary(old_rows, 'bq')
    b = verification_summary(new_rows, 'bq')
    pairs = [(x['bq'], y['bq']) for x, y in zip(old_rows, new_rows)]
    require(all((x['source'], x['cached']) == (y['source'], y['cached']) for x, y in pairs),
            'baseline cache reuse differs')
    return dict(
        old_cycle_ms=a['cycle_ms'], new_cycle_ms=b['cycle_ms'],
        cycle_change=b['cycle_ms']/a['cycle_ms'] - 1,
        decode_change=new_summary['bq']['decode_tok_s']['median']/old_summary['bq']['decode_tok_s']['median'] - 1,
        total_change=new_summary['bq']['total_ms']['median']/old_summary['bq']['total_ms']['median'] - 1,
        same_text=sum(x['text_sha256'] == y['text_sha256'] for x, y in pairs),
        same_counts=sum(draft_counts(x, 'bq') == draft_counts(y, 'bq') for x, y in pairs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--same-build', action='store_true',
                        help='require one binary, machine, model bundle and precision across all files')
    parser.add_argument('--baseline-dir', type=Path,
                        help='compare BQEngine timing and outputs against same-named JSONL runs in this directory')
    parser.add_argument('reports', nargs='+', type=Path)
    args = parser.parse_args()
    first = first_baseline = None
    for path in args.reports:
        quality = path.suffix == '.json'
        if quality:
            c, s = read_quality(path)
        else:
            c, s, measured = read_pairs(path)
        if args.same_build and first is not None:
            same_build(first, c, path)
        first = first or c
        if quality:
            print(f'{path.name}  answers ≤ {c["generate"]} tokens  {c["rows"]}  build={c["binary_sha256"][:12]}')
            for group, counts in s.items():
                print(f'  {group:6} ' + '  '.join(f'{name} {n}/{counts["cases"]}'
                                                 for name, n in counts.items() if name != 'cases'))
            continue
        print(f'{path.name}  {c["case"]} {c["tokens"]} → {c["generate"]}  {c["cache"]} / {c["rows"]}  '
              f'T={c["temperature"]}  build={c["binary_sha256"][:12]}')
        settings = measured[0]['bq']['runtime']
        layout = check_kernel_layout(settings)
        if layout:
            print(f'  BQ {layout[0]} {layout[1]}  draft projection {settings["draft_projection"]}')
        print('  metric                 BQ median        P95      stdev     Splash median        P95      stdev    BQ/Splash')
        for key, ratio in s['comparison'].items():
            a, b = s['bq'][key], s['splash'][key]
            print(f'  {key:18} {a["median"]:12.2f} {a["p95"]:10.2f} {a["stdev"]:10.2f}  '
                  f'{b["median"]:15.2f} {b["p95"]:10.2f} {b["stdev"]:10.2f}  {ratio["bq_over_splash"]:11.1%}')
        print(f'  identical completions {s["same_text"]}/{s["pairs"]}')
        for name in ('bq', 'splash'):
            v = verification_summary(measured, name)
            print(f'  {name:6} unique_texts={s["unique_texts"][name]}  '
                  f'medians  cycles={v["cycles"]:g}  accepted={v["accepted"]:g}  '
                  f'proposed={v["proposed"]:g}  client_ms_per_cycle={v["cycle_ms"]:.2f}')
            if 'target_passes' in v:
                print(f'         including target-only tail  target_passes={v["target_passes"]:g}  '
                      f'client_ms_per_target_pass={v["target_pass_ms"]:.2f}')
        if args.baseline_dir:
            previous = args.baseline_dir / path.name
            before = read_pairs(previous)
            if args.same_build and first_baseline is not None:
                same_build(first_baseline, before[0], previous)
            first_baseline = first_baseline or before[0]
            diff = compare_builds(before, (c, s, measured))
            print(f'  BQ vs {before[0]["binary_sha256"][:12]}  '
                  f'ms/cycle {diff["old_cycle_ms"]:.2f} -> {diff["new_cycle_ms"]:.2f} '
                  f'({diff["cycle_change"]:+.1%})  decode {diff["decode_change"]:+.1%}  '
                  f'total {diff["total_change"]:+.1%}  identical text {diff["same_text"]}/{len(measured)}  '
                  f'same cycle/proposal/acceptance counts {diff["same_counts"]}/{len(measured)}')


if __name__ == '__main__':
    main()
