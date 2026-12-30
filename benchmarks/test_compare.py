"""Test report validation and paired statistics without loading a model."""
import ctypes
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from compare import (FIELD_TASK, bq_request, bq_settings, cache_seed, field_notes, identity, inputs,
                     manifest, measurements, model_files, process_peak, short_prompt, summarize)
from draft_gain import summarize as draft_summary
from fixed_rows import prediction_differences, retained_tokens, summarize as fixed_summary
from quality import CASES, answer_prefix, answer_text, grade, scores
from report import (check_identity, check_runtime, compare_builds, read_pairs, read_quality,
                    read_report, same_build, verification_summary)
import seed_sweep


def config():
    files = [dict(name=n, sha256='0'*64, bytes=3)
             for n in ('model-00001-of-00002.gguf', 'model-00002-of-00002.gguf', 'model.safetensors', 'config.json')]
    return dict(version='Splash 1.9.3', smoke=False, warmup=3, runs=10, tokens=2, ids=[1, 2],
                machine={'chip': 'test'}, repo='test', files=files, weights='original',
                generate=3, cache='cold', temperature=0., record_text=True, memory=1, context=8,
                kv='bf16', state='fp32', rows='auto', binary_sha256='a'*64,
                activations={'bq': 'bf16', 'splash': 'bf16'})


class ReportTests(unittest.TestCase):
    def test_process_peak_rechecks_inconsistent_counters_without_guessing(self):
        def read(pid, version, ptr):
            self.assertEqual((pid, version), (42, 4))
            info = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint64))
            info[9], info[30] = next(samples)
            return 0

        proc = SimpleNamespace(proc_pid_rusage=read)
        samples = iter([(100, 90), (100, 114)])
        self.assertEqual(process_peak(proc, 42), 114)
        samples = iter([(0, 90), (110, 109), (10, 110)])
        with self.assertRaisesRegex(RuntimeError, 'invalid Darwin footprint counters'):
            process_peak(proc, 42)

    def test_field_notes_keep_the_english_question_and_never_restart_the_record_numbers(self):
        args = SimpleNamespace(bin='test', model='test', tokens=520, case='en')

        def tokenize(cmd):
            text = cmd[-1]
            if text == FIELD_TASK:
                return b'[810,811]'
            return json.dumps([int(line.split()[1].rstrip(':')) for line in text.splitlines()]).encode()

        with patch('compare.sp.check_output', side_effect=tokenize):
            self.assertEqual(inputs(args), (list(range(128)) * 5)[:518] + [810, 811])
            args.case = 'en-notes'
            self.assertEqual(inputs(args), list(range(1, 519)) + [810, 811])
        self.assertEqual(field_notes(1, 16), field_notes(1, 5) + field_notes(6, 11))

    def test_fixed_tree_checks_next_token_on_retained_rows_including_last_anchor(self):
        tree = dict(origin=512, tokens=list(range(8)), parents=[0, 0, 0, 1, 3, 2, 2, 5], retained_rows=[0, 2, 5])
        # The first retained row predicts output 2, and the last one predicts
        # the first token of the next cycle, which is absent from this tree.
        scores = [2, 0, 4, 0, 0, 10, 0, 0]
        sha = hashlib.sha256(json.dumps([[512, scores]], separators=(',', ':')).encode()).hexdigest()
        data = dict(inputs=[tree], confirmed_prefix=[0, 2, 5], splash_output=[0, 2, 5, 10],
                    release_sha256={'tiled': '1' * 64}, target_predictions={'tiled': [scores]},
                    rounds=[dict(tiled=dict(prediction_digest=sha))])
        self.assertEqual(prediction_differences(data), {'tiled': [3]})
        scores[5] = 11
        with self.assertRaises(RuntimeError):
            prediction_differences(data)

    def test_fixed_tree_vocabulary_includes_qwen_special_tokens(self):
        tree = dict(origin=512, tokens=[248319] + list(range(7)), parents=[0] * 8, retained_rows=[0])
        self.assertEqual(retained_tokens([tree], 512, 248320), [248319])
        with self.assertRaisesRegex(RuntimeError, 'valid token'):
            retained_tokens([tree], 512)
        tree['tokens'][0] = 248320
        with self.assertRaisesRegex(RuntimeError, 'valid token'):
            retained_tokens([tree], 512, 248320)

    def test_fixed_tree_checks_paths_and_recomputes_paired_gpu_time(self):
        tree = dict(origin=512, tokens=list(range(8)), parents=[0, 0, 0, 1, 3, 2, 2, 5], retained_rows=[0, 2, 5])
        self.assertEqual(retained_tokens([tree, dict(tree, origin=515)], 512), [0, 2, 5] * 2)
        for edit in (dict(origin=511), dict(parents=[0] * 7 + [7]), dict(retained_rows=[0, 1, 5]),
                     dict(tokens=[1.5] * 8), dict(retained_rows=[0, True])):
            with self.assertRaises(RuntimeError):
                retained_tokens([dict(tree, **edit)], 512)
        records = []
        for i in range(-3, 10):
            entry = dict(prediction_digest='1' * 64, draft_ms=[1., 3.], target_ms=[50., 30.] if i >= 0 else [100., 100.])
            records.append(dict(round=i, order=['tiled', 'splash'], tiled=entry, splash=entry))
        data = dict(inputs=[tree, dict(tree, origin=515)], warmup=3, runs=10, rounds=records,
                    release_sha256=dict(tiled='2' * 64), diagnostic_sha256=dict(tiled='3' * 64, splash='4' * 64))
        self.assertEqual(fixed_summary(data)['tiled']['gpu_ms']['median'], 42.)
        with self.assertRaises(RuntimeError):
            fixed_summary(dict(data, diagnostic_sha256={'tiled': '3' * 64}))
        with self.assertRaises(RuntimeError):
            fixed_summary(dict(data, rounds=[dict(records[0], order=['tiled', 'tiled']), *records[1:]]))
        records[5]['tiled']['target_ms'] = [1., float('nan')]
        with self.assertRaises(RuntimeError):
            fixed_summary(data)

    def test_replay_rejects_incomplete_pairs_or_tampered_counts_text_and_summary(self):
        c = config()
        pairs = []
        for i in range(-3, 10):
            pair = dict(round=i, warmup=i < 0)
            for name in ('bq', 'splash'):
                runtime = dict(max_context=8, kv='bf16', state='fp32', verify_rows='auto',
                               ple_bytes=32<<20, disk_limit_bytes=0,
                               process_peaks=[90, 100], memory_limit_bytes=1<<20, metal_limit_bytes=1<<20,
                               peak_bytes=80, draft_resident_bytes=22, draft='dflash2-bf16', activations='bf16')
                engine = dict(cycles=1, accepted='1', proposed='2', accepted_draft_tokens=1, drafted_tokens=2,
                              prompt_tokens=2, output_tokens=3, invalid_cache=0,
                              cached_tokens=0, cache='miss', metal_peak_bytes=80)
                row = measurements(1., 1.125, 1.5, b'abc', 2, 0, 3, 'miss', engine)
                row.update(engine_peak_bytes=80, process_peak_bytes=100, runtime=runtime)
                pair[name] = row
            pairs.append(pair)
        lines = [{'config': c}, *pairs, {'summary': summarize(pairs[3:])}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.jsonl'

            def check(records):
                path.write_text(''.join(json.dumps(r)+'\n' for r in records))
                return read_report(path)

            self.assertEqual(check(lines)[1]['pairs'], 10)
            self.assertEqual(read_pairs(path)[2], pairs[3:])
            sampled = dict(c, temperature=.65)
            sweep = [dict(pairs[3], seed=i, order=seed_sweep.order(i)) for i in range(1, 17)]
            stats = seed_sweep.summarize(sampled, pairs[3], sweep)
            self.assertEqual((stats['pairs'], stats['same_text'], stats['faster_decode']), (16, 16, 0))
            for invalid in (sweep[:-1], [sweep[1], *sweep[1:]],
                            [dict(sweep[0], order=sweep[1]['order']), *sweep[1:]],
                            [dict(sweep[0], splash=dict(sweep[0]['splash'], text='other')), *sweep[1:]]):
                with self.assertRaises(RuntimeError):
                    seed_sweep.summarize(sampled, pairs[3], invalid)
            invalid = dict(pairs[0]['bq'], engine=dict(pairs[0]['bq']['engine'], write_behind_ms=2., write_wait_ms=0.))
            with self.assertRaisesRegex(RuntimeError, 'unexpected background write'):
                check([lines[0], dict(pairs[0], bq=invalid), *lines[2:]])
            with self.assertRaisesRegex(RuntimeError, 'cache prefix'):
                check([{'config': dict(c, cache_prefix_tokens=1)}, *lines[1:]])
            tokens = [1, 2] * 32
            hot_config = dict(c, cache='hot', tokens=64, context=128, ids=tokens, cache_prefix_tokens=32,
                              cache_seed_ids=cache_seed(tokens, 32, 'hot'))
            self.assertEqual(hot_config['cache_seed_ids'], tokens[:32] + [2])
            partial = []
            for pair in pairs:
                saved = pair.copy()
                for name in ('bq', 'splash'):
                    row = pair[name]
                    saved[name] = dict(row, prompt=64, cached=32, source='memory', prefill_tok_s=256.,
                                       runtime=dict(row['runtime'], max_context=128),
                                       engine=dict(row['engine'], prompt_tokens=64, cache='memory', cached_tokens=32))
                partial.append(saved)
            hot = [{'config': hot_config}, *partial, {'summary': summarize(partial[3:])}]
            self.assertEqual(check(hot)[1]['pairs'], 10)
            with self.assertRaisesRegex(RuntimeError, 'inconsistent cache seed'):
                check([{'config': dict(hot_config, cache_seed_ids=tokens[:33])}, *hot[1:]])
            partial[0]['splash']['cached'] = 31
            with self.assertRaisesRegex(RuntimeError, 'cached prefix length'):
                check(hot)
            with self.assertRaises(RuntimeError):
                check(lines[:-1])
            for name, key, value in [('bq', 'accepted', '3'), ('splash', 'accepted_draft_tokens', -1),
                                     ('bq', 'proposed', '0'), ('splash', 'drafted_tokens', 0)]:
                bad = dict(pairs[0][name], engine={**pairs[0][name]['engine'], key: value})
                with self.assertRaisesRegex(RuntimeError, 'invalid draft counts'):
                    check([lines[0], {**pairs[0], name: bad}, *lines[2:]])
            for k, value in [('output', 2), ('text', 'abc!'), ('ttft_ms', 60), ('source', 'memory'),
                             ('runtime', dict(runtime, kv='fp32')), ('engine', dict(engine, invalid_cache=1))]:
                changed = dict(pairs[5], bq={**pairs[5]['bq'], k: value})
                with self.assertRaises(RuntimeError):
                    check([*lines[:6], changed, *lines[7:]])
            with self.assertRaises(RuntimeError):
                check([*lines[:-1], {'summary': {}}])

    def test_cycle_time_is_the_median_of_individual_client_intervals(self):
        pairs = []
        for cycles, elapsed in [(1, 20), (4, 40), (8, 32)]:
            pairs.append(dict(
                bq=dict(ttft_ms=12, total_ms=12+elapsed,
                        engine=dict(cycles=str(cycles), proposed='9', accepted='3')),
                splash=dict(ttft_ms=10, total_ms=10+elapsed,
                            engine=dict(cycles=cycles, drafted_tokens=11, accepted_draft_tokens=4))))
        self.assertEqual(verification_summary(pairs, 'bq'), dict(cycles=4, proposed=9, accepted=3, cycle_ms=10))
        self.assertEqual(verification_summary(pairs, 'splash'), dict(cycles=4, proposed=11, accepted=4, cycle_ms=10))
        for row, count in zip(pairs, (2, 5, 8)):
            row['bq']['engine']['target_passes'] = str(count)
        self.assertEqual(verification_summary(pairs, 'bq'),
                         dict(cycles=4, proposed=9, accepted=3, cycle_ms=10, target_passes=5, target_pass_ms=8))
        pairs[0]['bq']['engine']['target_passes'] = '3'
        with self.assertRaisesRegex(RuntimeError, 'target pass count'):
            verification_summary(pairs, 'bq')

    def test_revision_comparison_checks_the_workload_and_exposes_different_outputs(self):
        def report(c, duration, text, cycles, cached=0):
            bq = dict(ttft_ms=10, total_ms=10+duration, source='miss', cached=cached, text_sha256=text,
                      engine=dict(cycles=str(cycles), accepted='1', proposed='2'))
            summary = dict(bq=dict(decode_tok_s=dict(median=2000/duration), total_ms=dict(median=10+duration)))
            return c, summary, [dict(bq=bq)]

        before = report(config(), 40, 'a', 2)
        new = dict(config(), started_utc='later', binary_sha256='b'*64)
        comparison = compare_builds(before, report(new, 20, 'a', 2))
        self.assertEqual(comparison['cycle_change'], -0.5)
        self.assertEqual(comparison['decode_change'], 1)
        self.assertAlmostEqual(comparison['total_change'], -0.4)
        self.assertEqual((comparison['same_text'], comparison['same_counts']), (1, 1))
        changed = compare_builds(before, report(new, 20, 'b', 1))
        self.assertEqual((changed['same_text'], changed['same_counts'], changed['cycle_change']), (0, 0, 0))
        for key, value in [('ids', [2, 1]), ('rows', 'all'), ('temperature', 1), ('memory', 2)]:
            with self.assertRaisesRegex(RuntimeError, key):
                compare_builds(before, report({**new, key: value}, 20, 'a', 2))
        with self.assertRaisesRegex(RuntimeError, 'cache reuse'):
            compare_builds(before, report(new, 20, 'a', 2, cached=1))

    def test_identity_requires_all_shards_and_cohort_rejects_different_builds(self):
        c = config()
        check_identity(c, 'complete')
        with self.assertRaises(RuntimeError):
            check_identity(dict(c, files=c['files'][:1] + c['files'][2:]), 'missing second shard')
        same_build(c, dict(c, context=132096, rows='all', memory=32768), 'different scenario')
        for field in ('files', 'binary_sha256', 'machine', 'activations', 'repo'):
            with self.assertRaisesRegex(RuntimeError, field):
                same_build(c, dict(c, **{field: 'other'}), 'different build')

    def test_target_only_must_be_requested_and_preserves_confirmed_ids(self):
        ready = (b'ready draft=off verify_rows=all activations=bf16 kv=bf16 state=fp32 '
                 b'max_context=8 ple_bytes=33554432 metal_limit_bytes=1048576')
        settings = SimpleNamespace(rows='all', activations='bf16', context=8, memory=1)
        with self.assertRaises(RuntimeError):
            bq_settings(settings, ready)
        bq_settings(settings, ready, target_only=True)
        frames = (b'token 71\ntoken 99\ndone bytes=2 prompt_tokens=1 output_tokens=2 '
                  b'cached_tokens=0 cache=miss\nok\n')
        pipe = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(frames))
        self.assertEqual(bq_request(pipe, [88], keep_ids=True)['confirmed_ids'], [71, 99])
        self.assertEqual(pipe.stdin.getvalue(), b'88\n')

    def test_quality_rechecks_answers_truncation_target_ids_and_completeness(self):
        self.assertFalse(grade('35', 3, 3, '35'))
        self.assertFalse(grade('**35**', 2, 3, '35'))
        c = dict(config(), check_target=True, group='code')
        items = []
        for group, prompt, expected in CASES:
            if group == c['group']:
                answer = dict(answer=' '+expected+'\n', passed=True, output=1)
                bq = dict(answer, confirmed_ids=[42])
                items.append(dict(group=group, prompt=prompt, expected=expected, ids=[1],
                                  bq=bq, splash=answer, target=dict(bq)))
        data = dict(config=c, results=items, summary=scores(items, ('bq', 'splash', 'target')))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'answers.json'

            def check(records):
                path.write_text(json.dumps(records))
                return read_quality(path)

            self.assertEqual(check(data)[1]['code']['target'], 3)
            bq = dict(family='Qwen4-35B-A3B', draft='dflash2-bf16', activations='bf16', kv='bf16',
                      state='fp32', qwen_kernels='tiled', draft_projection='af4g64', mapped_expert_bytes='0')
            runtime = dict(bq=bq, target=dict(bq, draft='off', draft_projection='off'), splash={})
            self.assertEqual(check(dict(data, runtime=runtime))[1]['code']['target'], 3)
            runtime['target']['qwen_kernels'] = 'standard'
            with self.assertRaisesRegex(RuntimeError, 'answer runtime settings'):
                check(dict(data, runtime=runtime))
            with self.assertRaises(RuntimeError):
                check(dict(data, results=items[:-1]))
            with self.assertRaises(RuntimeError):
                check(dict(data, summary={}))
            for name, fields in [('target', dict(confirmed_ids=[43])), ('bq', dict(output=3)),
                                 ('splash', dict(answer='55')), ('splash', dict(passed=False))]:
                bad = dict(items[0], **{name: dict(items[0][name], **fields)})
                with self.assertRaises(RuntimeError):
                    check(dict(data, results=[bad, *items[1:]]))

    def test_qwen_layout_checks_family_precision_and_draft_projection(self):
        settings = SimpleNamespace(rows='all', activations='bf16', context=8192, memory=27648, family='Qwen4-35B-A3B')
        ready = (b'ready family=Qwen4-35B-A3B draft=dflash2-bf16 verify_rows=all activations=bf16 '
                 b'kv=bf16 state=fp32 max_context=8192 ple_bytes=33554432 metal_limit_bytes=28991029248')
        bq_settings(settings, ready)
        bq_settings(settings, ready + b' qwen_kernels=standard draft_projection=bf16')
        tiled = ready + b' qwen_kernels=tiled draft_projection=af4g64 mapped_expert_bytes=0'
        bq_settings(settings, tiled)
        bq_settings(settings, tiled.replace(b'dflash2-bf16', b'off').replace(b'af4g64', b'off'), target_only=True)
        for bad in (tiled.replace(b'af4g64', b'bf16'), tiled.replace(b'qwen_kernels', b'inkling_kernels'),
                    tiled + b' inkling_kernels=tiled', ready + b' draft_projection=af4g64',
                    tiled.replace(b'mapped_expert_bytes=0', b'mapped_expert_bytes=1')):
            with self.assertRaisesRegex(RuntimeError, 'Qwen4'):
                bq_settings(settings, bad)
        settings.activations = 'fp32'
        with self.assertRaisesRegex(RuntimeError, 'tiled'):
            bq_settings(settings, tiled.replace(b'activations=bf16', b'activations=fp32'))

    def test_inkling_family_has_no_ple_and_requires_all_visits(self):
        c = dict(config(), family='Inkling-2-Mini')
        settings = SimpleNamespace(rows='auto', activations='bf16', context=8, memory=1, family=c['family'])
        self.assertEqual(short_prompt(settings), [371, 151451, 149879, 151194, 149884])
        ready = (b'ready family=Inkling-2-Mini draft=dflash2-bf16 verify_rows=auto activations=bf16 '
                 b'kv=bf16 state=fp32 max_context=8 ple_bytes=0 metal_limit_bytes=1048576')
        bq_settings(settings, ready)
        tiled = ready + b' inkling_kernels=tiled draft_projection=af4g64 mapped_expert_bytes=0'
        bq_settings(settings, tiled)
        bq_settings(settings, ready + b' inkling_kernels=standard draft_projection=bf16')
        bq_settings(settings, tiled.replace(b'dflash2-bf16', b'off').replace(b'af4g64', b'off'), target_only=True)
        for bad in (tiled.replace(b'af4g64', b'bf16'), tiled.replace(b'mapped_expert_bytes=0', b'mapped_expert_bytes=1'),
                    tiled.replace(b'inkling_kernels=tiled', b'inkling_kernels=auto')):
            with self.assertRaisesRegex(RuntimeError, 'Inkling'):
                bq_settings(settings, bad)
        with self.assertRaisesRegex(RuntimeError, 'family'):
            bq_settings(settings, ready.replace(b'Inkling-2-Mini', b'Qwen4-35B-A3B'))
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            bq_settings(settings, ready.replace(b'ple_bytes=0', b'ple_bytes=33554432'))
        runtime = dict(max_context=8, kv='bf16', state='fp32', verify_rows='auto', activations='bf16',
                       ple_bytes=0, disk_limit_bytes=0, memory_limit_bytes=1<<20, process_peaks=[1, 20],
                       draft_resident_bytes=10, peak_bytes=15, attention_layers=48)
        row = dict(engine=dict(cycles=1, drafted_tokens=2, accepted_draft_tokens=1), output=3,
                   runtime=runtime, engine_peak_bytes=15, process_peak_bytes=20)
        check_runtime(c, row, 'splash', 'inkling')
        for key, wrong in [('attention_layers', 24), ('ple_bytes', 32<<20), ('activations', 'fp32')]:
            with self.assertRaises(RuntimeError):
                check_runtime(c, dict(row, runtime=dict(runtime, **{key: wrong})), 'splash', 'inkling')

    def test_inkling_quality_only_removes_the_trailing_protocol_marker(self):
        family = 'Inkling-2-Mini'
        self.assertEqual(answer_prefix(family), [200001, 200004])
        self.assertEqual(answer_text('35<|end_message|>', family), '35')
        self.assertEqual(answer_text('35<|end_message|>x', family), '35<|end_message|>x')
        self.assertEqual(answer_text('35<|end_message|>', 'Qwen4-35B-A3B'), '35<|end_message|>')
        self.assertFalse(grade(answer_text('**35**<|end_message|>', family), 4, 64, '35'))
        items = []
        for group, prompt, expected in CASES:
            if group == 'zh':
                bq = dict(answer=expected, raw_text=expected+'<|end_message|>', passed=True, output=2)
                items.append(dict(group=group, prompt=prompt, expected=expected, ids=[1, *answer_prefix(family)],
                                  bq=bq, splash=dict(bq, raw_text=expected)))
        c = dict(config(), family=family, group='zh', answer_prefix=answer_prefix(family))
        data = dict(config=c, results=items, summary=scores(items, ('bq', 'splash')))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'answers.json'
            path.write_text(json.dumps(data))
            self.assertEqual(read_quality(path)[1]['zh']['bq'], 3)
            items[0]['bq']['raw_text'] = 'other'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(RuntimeError, 'raw text'):
                read_quality(path)

    def test_manifest_hashes_each_resolved_file_but_keeps_split_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft = root / 'draft'
            draft.mkdir()
            for name in ('model.safetensors', 'config.json'):
                (draft / name).write_bytes(name.encode())
            first = root / 'target-00001-of-00002.gguf'
            second = root / 'target-00002-of-00002.gguf'
            blob = root / 'blob'
            blob.write_bytes(b'abc')
            first.symlink_to(blob)
            with self.assertRaises(RuntimeError):
                model_files(first, draft)
            second.write_bytes(b'xyz')
            with self.assertRaises(RuntimeError):
                model_files(second, draft)
            files = model_files(first, draft)
            before = [identity(p) for p in files]
            self.assertEqual(files[:2], [first, second])
            entries = manifest(files, True)
            self.assertEqual(len(entries), 4)
            self.assertEqual(entries[0]['name'], first.name)
            self.assertEqual(entries[0]['sha256'], hashlib.sha256(b'abc').hexdigest())
            self.assertNotIn('sha256', manifest(files, False)[0])
            replacement = root / 'updated'
            replacement.write_bytes(b'123')
            replacement.replace(blob)
            self.assertNotEqual(before, [identity(p) for p in files])
            self.assertNotEqual(entries[0], manifest(files, True)[0])

    def test_draft_comparison_requires_identical_ids_even_in_warmups(self):
        c = config()

        def row(enabled):
            runtime = dict(draft='dflash2-bf16' if enabled else 'off', activations='bf16', state='fp32',
                           kv='bf16', verify_rows='auto', max_context=8, metal_limit_bytes=1<<20)
            stats = dict(cycles=int(enabled), metal_peak_bytes=100, invalid_cache=0, output_tokens=3)
            r = measurements(1., 1.125, 1.25 if enabled else 1.375, b'abc', 2, 0, 3, 'miss', stats)
            return dict(r, confirmed_ids=[1, 2, 3], runtime=runtime)

        rows = [dict(round=i, off=row(False), on=row(True)) for i in range(-3, 10)]
        self.assertEqual(draft_summary(c, rows)['decode_speedup'], 2.)
        rows[0]['off']['engine']['target_passes'] = 1
        with self.assertRaisesRegex(RuntimeError, 'target passes'):
            draft_summary(c, rows)
        rows[0]['off']['engine']['target_passes'] = 2
        rows[0]['on']['engine']['target_passes'] = 1
        self.assertEqual(draft_summary(c, rows)['decode_speedup'], 2.)
        rows[0]['on']['confirmed_ids'][0] = 42
        with self.assertRaisesRegex(RuntimeError, 'confirmed_ids'):
            draft_summary(c, rows)
        rows[0]['on'] = row(True)
        rows[10]['off']['runtime']['draft'] = 'dflash2-bf16'
        with self.assertRaisesRegex(RuntimeError, 'verification'):
            draft_summary(c, rows)

    def test_medians_keep_latency_and_throughput_directions_separate(self):
        def result(ttft, speed, text):
            return dict(ttft_ms=ttft, total_ms=12., decode_tok_s=speed, prefill_tok_s=200./ttft,
                        cached=0, process_peak_bytes=100, engine_peak_bytes=80, text_sha256=text)

        pairs = [dict(bq=result(i, 10, 'a'), splash=result(6, 12, 'a' if i % 2 else 'b'))
                 for i in range(1, 11)]
        summary = summarize(pairs)
        self.assertEqual(summary['pairs'], 10)
        self.assertEqual(summary['same_text'], 5)
        self.assertEqual(summary['unique_texts'], dict(bq=1, splash=2))
        self.assertEqual(summary['bq']['ttft_ms']['median'], 5.5)
        self.assertEqual(summary['bq']['ttft_ms']['p95'], 10)
        self.assertIsNotNone(summary['bq']['ttft_ms']['stdev'])
        checks = summary['comparison']
        self.assertTrue(checks['ttft_ms']['meets_median_target'])
        self.assertTrue(checks['total_ms']['meets_median_target'])
        self.assertTrue(checks['prefill_tok_s']['meets_median_target'])
        self.assertFalse(checks['decode_tok_s']['meets_median_target'])
        pairs[0]['bq'].update(cached=100, prefill_tok_s=0.)
        pairs[0]['splash'].update(cached=96)
        self.assertNotIn('prefill_tok_s', summarize(pairs[:1])['comparison'])


if __name__ == '__main__':
    unittest.main()
