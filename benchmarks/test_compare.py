"""Test report validation and paired statistics without loading a model."""
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from compare import bq_request, bq_settings, identity, manifest, measurements, model_files, short_prompt, summarize
from draft_gain import summarize as draft_summary
from quality import CASES, answer_prefix, answer_text, grade, scores
from report import check_identity, check_runtime, read_quality, read_report, same_build


def config():
    files = [dict(name=n, sha256='0'*64, bytes=3)
             for n in ('model-00001-of-00002.gguf', 'model-00002-of-00002.gguf', 'model.safetensors', 'config.json')]
    return dict(version='Splash 1.9.3', smoke=False, warmup=3, runs=10, tokens=2, ids=[1, 2],
                machine={'chip': 'test'}, repo='test', files=files, weights='original',
                generate=3, cache='cold', temperature=0., record_text=True, memory=1, context=8,
                kv='bf16', state='fp32', rows='auto', binary_sha256='a'*64,
                activations={'bq': 'bf16', 'splash': 'bf16'})


class ReportTests(unittest.TestCase):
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
                engine = dict(cycles=1, prompt_tokens=2, output_tokens=3, invalid_cache=0,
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
            with self.assertRaises(RuntimeError):
                check(lines[:-1])
            for k, value in [('output', 2), ('text', 'abc!'), ('ttft_ms', 60), ('source', 'memory'),
                             ('runtime', dict(runtime, kv='fp32')), ('engine', dict(engine, invalid_cache=1))]:
                changed = dict(pairs[5], bq={**pairs[5]['bq'], k: value})
                with self.assertRaises(RuntimeError):
                    check([*lines[:6], changed, *lines[7:]])
            with self.assertRaises(RuntimeError):
                check([*lines[:-1], {'summary': {}}])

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
            with self.assertRaises(RuntimeError):
                check(dict(data, results=items[:-1]))
            with self.assertRaises(RuntimeError):
                check(dict(data, summary={}))
            for name, fields in [('target', dict(confirmed_ids=[43])), ('bq', dict(output=3)),
                                 ('splash', dict(answer='55')), ('splash', dict(passed=False))]:
                bad = dict(items[0], **{name: dict(items[0][name], **fields)})
                with self.assertRaises(RuntimeError):
                    check(dict(data, results=[bad, *items[1:]]))

    def test_inkling_family_has_no_ple_and_requires_all_visits(self):
        c = dict(config(), family='Inkling-2-Mini')
        settings = SimpleNamespace(rows='auto', activations='bf16', context=8, memory=1, family=c['family'])
        self.assertEqual(short_prompt(settings), [371, 151451, 149879, 151194, 149884])
        ready = (b'ready family=Inkling-2-Mini draft=dflash2-bf16 verify_rows=auto activations=bf16 '
                 b'kv=bf16 state=fp32 max_context=8 ple_bytes=0 metal_limit_bytes=1048576')
        bq_settings(settings, ready)
        with self.assertRaisesRegex(RuntimeError, 'family'):
            bq_settings(settings, ready.replace(b'Inkling-2-Mini', b'Qwen4-35B-A3B'))
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            bq_settings(settings, ready.replace(b'ple_bytes=0', b'ple_bytes=33554432'))
        runtime = dict(max_context=8, kv='bf16', state='fp32', verify_rows='auto', activations='bf16',
                       ple_bytes=0, disk_limit_bytes=0, memory_limit_bytes=1<<20, process_peaks=[1, 20],
                       draft_resident_bytes=10, peak_bytes=15, attention_layers=48)
        row = dict(engine=dict(cycles=1), runtime=runtime, engine_peak_bytes=15, process_peak_bytes=20)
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
