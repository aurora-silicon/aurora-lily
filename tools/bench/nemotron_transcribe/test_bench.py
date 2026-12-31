"""Host checks; no downloads, GPU, lock contention or checkpoints required."""

import contextlib
import io
import itertools
import json
import random
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import bench
import metrics


class MetricsTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(metrics.tokens("L’ACQUA e\u0300 blu-verde! ５"), ['lacqua', 'è', 'blu', 'verde', '5'])
        self.assertEqual(metrics.score({'text': 'one'}, {'text': 'one two three'})['wer'], 2)
        self.assertIsNone(metrics.score({'text': ''}, {'text': 'one'})['wer'])

    def test_distance_against_dynamic_program(self):
        rng = random.Random(17)
        for _ in range(60):
            a, b = [rng.choices('abcd', k=rng.randrange(110)) for _ in range(2)]
            row = list(range(len(b) + 1))
            for i, x in enumerate(a, 1):
                new = [i]
                for j, y in enumerate(b, 1):
                    new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
                row = new
            self.assertEqual(metrics.edits(a, b), row[-1])

    def test_assignment_against_permutations(self):
        rng = random.Random(42)
        for n in range(1, 7):
            cost = [[rng.randrange(10) for _ in range(n)] for _ in range(n)]
            best = min(sum(cost[i][j] for i, j in enumerate(p))
                       for p in itertools.permutations(range(n)))
            self.assertEqual(metrics.assignment(cost), best)

    def test_speakers(self):
        a = [{'speaker': 0, 'word': 'a b'}, {'speaker': 1, 'word': 'c'}]
        b = [{'speaker': 'one', 'word': 'c'}, {'speaker': 'two', 'word': 'a b'}]
        self.assertEqual(metrics.cp_edits(a, b), 0)
        self.assertEqual(metrics.cp_edits(a, b[1:]), 1)
        self.assertEqual(metrics.cp_edits(b[1:], a), 1)
        self.assertEqual(metrics.cp_edits(a, []), 3)
        check = metrics.diagnostics(dict(text='a', words=[dict(a[0], speaker_slot=3)],
                                         segments=[{'speaker': 3}]), 2)
        self.assertEqual((check['unknown_slots'], check['unlabelled']), (0, 0))

    def test_alignment(self):
        a = [dict(word='first', start=0, end=1), dict(word='last', start=2, end=3)]
        b = [a[0], dict(word='extra', start=1, end=2), dict(word='last', start=2.5, end=3)]
        self.assertEqual(metrics.timestamps(a, b), dict(timed_ref=2, matched=2, start_mae_s=.25, end_mae_s=0))
        self.assertEqual(metrics.timestamps(a, []), dict(timed_ref=2, matched=0))
        check = metrics.diagnostics(dict(text='a', words=b[::-1] + [{'word': 'bad'}]), 4)
        self.assertFalse(check['words_match_text'])
        self.assertEqual((check['invalid_times'], check['backwards_starts']), (1, 2))

    def test_translation(self):
        self.assertEqual(metrics.chrf('ci ao', 'ciao'), 100)
        self.assertEqual(metrics.chrf('ciao', ''), 0)
        self.assertAlmostEqual(metrics.chrf('ab', 'ac'), 25)

    def test_pair_ratios_follow_trial_not_order(self):
        rows = [dict(id='case', trial=t, engine=e, wall={'seconds': s}, stages={})
                for t, e, s in [(1, 'lily', 2), (1, 'mtp', 1), (2, 'mtp', 8), (2, 'lily', 4)]]
        result, = bench.comparisons(rows)
        self.assertEqual(list(result['timings']), ['wall'])
        wall = result['timings']['wall']
        self.assertEqual(wall['variant_wins'], 1)
        self.assertEqual(wall['speedup'], dict(median=1.25, min=.5, max=2))

    def test_summary_is_micro_averaged(self):
        rows = [dict(engine='lily', dataset='x', duration=2, wall={'seconds': 1}, stages={},
                     truth=dict(errors=e, ref_tokens=n)) for e, n in [(1, 1), (0, 9)]]
        result, = bench.summarize(rows)
        self.assertEqual(result['truth']['wer'], .1)
        self.assertEqual(result['rtf'], .5)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / 'out'
        self.manifest = self.root / 'test.jsonl'
        self.wav = self.root / 'speech.wav'
        with wave.open(str(self.wav), 'wb') as f:
            f.setparams((1, 2, 16000, 0, 'NONE', ''))
            f.writeframes(bytes(32000))
        self.case = dict(id='test', dataset='speech', audio=self.wav.name, text='Hello', language='en')
        self.manifest.write_text(json.dumps(self.case))
        self.args = ['--manifest', str(self.manifest)]

    def test_ami_and_earnings(self):
        ami = self.root / 'turns.json'
        ami.write_text(json.dumps([dict(speaker='A', start_time=2, words='world'),
                                   dict(speaker='B', start_time=-.1, words='hello')]))
        truth = bench.reference(ami)
        self.assertEqual(truth['text'], 'hello world')
        self.assertFalse(metrics.timed(truth['words']))
        nlp = self.root / 'sample.nlp'
        nlp.write_text('token|speaker|ts|endTs|punctuation\nhello|0|||\nworld|1|1|2|.\n')
        ref = bench.reference(nlp)
        self.assertEqual(metrics.score(truth, ref)['cpwer'], 0)
        self.assertEqual(metrics.timed(ref['words']), [('world', 1, 2)])

    def test_dry_translation(self):
        self.manifest.write_text(json.dumps(dict(self.case, target_language='it')))
        with contextlib.redirect_stdout(io.StringIO()) as f, patch('bench.invoke') as invoke:
            bench.main(self.args)
            invoke.assert_not_called()
        lily, nemo = f.getvalue().splitlines()
        self.assertIn('--task translate --target-language it', lily)
        self.assertIn('--translate-to it', nemo)
        self.assertNotIn('--timestamps', lily)
        self.assertNotIn('--word-times', nemo)

    def test_default_cases(self):
        root = self.root / 'test_files'
        for name in ['asr/wav/test/jfk.wav', 'diar/ami_en2002d_2132.wav']:
            path = root / name
            path.parent.mkdir(parents=True)
            path.write_bytes(self.wav.read_bytes())
        path.with_suffix('.json').write_text('[{"speaker":1,"start_time":0,"words":"ok"}]')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            bench.main(['--nemo-root', str(self.root), '--long', str(self.wav)])
        self.assertEqual(len(output.getvalue().splitlines()), 6)
        self.assertEqual(output.getvalue().count('--diarize'), 2)

    def test_compare(self):
        cli = self.root / 'lily'
        cli.write_text(f'''#!/usr/bin/env python3
import json, os, sys
assert 'LILY_INT8_MOE' not in os.environ
mtp = os.environ.get('LILY_NEMOTRON_TRANSCRIBE_MTP') == '1'
assert os.environ['LILY_TRANSCRIBE_MTP_STATS'] == '1'
if mtp:
    print('SALM MTP: drafted=8 accepted=6', file=sys.stderr)
with open({str(self.root / 'order')!r}, 'a') as log:
    print('B' if mtp else 'A', file=log)
print(json.dumps(dict(text='hello' if mtp else 'Hello',
                      usage={{'prompt_tokens': 10, 'completion_tokens': 5}},
                      timings={{'prefill_s': 1 if mtp else 4, 'decode_s': 2,
                               'encode_s': 1, 'inference_s': 4 if mtp else 7}})))
''')
        cli.chmod(0o700)
        args = self.args + ['--out', str(self.out), '--compare', 'mtp', '--lily', str(cli),
                            '--model', str(self.wav), '--encoder', str(self.wav)]
        with patch.dict('os.environ', LILY_INT8_MOE='0', LILY_NEMOTRON_TRANSCRIBE_MTP='1'), \
                contextlib.redirect_stdout(io.StringIO()):
            bench.main(args)
        self.assertEqual((self.root / 'order').read_text().split(), list('BAABBAABBA'))
        rows = [json.loads(line) for line in (self.out / 'runs.jsonl').read_text().splitlines()]
        self.assertEqual(sum(r['warmup'] for r in rows), 2)
        self.assertEqual(rows[0]['mtp'], [dict(drafted=8, accepted=6)])
        self.assertEqual(rows[0]['vs_default']['wer'], 0)
        self.assertFalse(rows[0]['matches_default']['text'])
        stages = {'decoder_s', 'encode_s', 'inference_s'}
        for row in rows:
            self.assertEqual(set(row['stages']), stages)
            self.assertNotIn('tokens_per_s', row['stages']['decoder_s'])
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual([r['runs'] for r in summary], [4, 4])
        for r in summary:
            self.assertEqual(set(r['median_stage_rtf']), stages)
        result, = json.loads((self.out / 'pairs.json').read_text())
        self.assertEqual(set(result['timings']), stages | {'wall'})
        self.assertEqual(result['timings']['decoder_s']['variant_wins'], 4)
        self.assertEqual(result['timings']['decoder_s']['speedup']['median'], 2)

    def test_compare_rejects_silent_mtp_fallback(self):
        def fake(cmd, engine, stem, timeout):
            Path(f'{stem}.log').write_text('')
            return {'text': 'hello'}, 1

        args = self.args + ['--out', str(self.out), '--compare', 'mtp', '--lily', str(self.wav),
                            '--model', str(self.wav), '--encoder', str(self.wav)]
        with patch('bench.invoke', side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'no MTP statistics'):
                bench.main(args)
        self.assertFalse((self.out / 'pairs.json').exists())

    def test_invalid_mtp_statistics(self):
        path = self.root / 'mtp.log'
        path.write_text('SALM MTP: drafted=8 accepted=0\nSALM MTP: drafted=0 accepted=0\n')
        with self.assertRaisesRegex(ValueError, 'drafted zero'):
            bench.comparison_evidence('mtp', 'mtp', path)
        with self.assertRaisesRegex(ValueError, 'unexpected MTP'):
            bench.comparison_evidence('mtp', 'lily', path)

    def test_route_proof(self):
        for route in ['grouped', 'int8', 'staged', 'fa']:
            variant = route + '-off'
            marker = f'SALM route: {route}\n'

            def fake(cmd, engine, stem, timeout):
                self.assertIn('LILY_TRANSCRIBE_TRACE_ROUTES=1', cmd)
                log = marker if engine == 'lily' else marker.rstrip() + ' disabled\n'
                if engine == wrong_arm and stem.name.startswith('test-1-'):
                    log = marker if engine == variant else 'SALM route: other\n'
                Path(f'{stem}.log').write_text(log)
                return dict(text='hello', timings=dict(prefill_s=1, decode_s=2)), 1

            for wrong_arm in ['lily', variant, None]:
                out = self.root / f'{variant}-{wrong_arm}'
                args = self.args + ['--out', str(out), '--compare', variant, '--repeat', '1',
                                    '--lily', str(self.wav), '--model', str(self.wav),
                                    '--encoder', str(self.wav)]
                with self.subTest(route=route, wrong_arm=wrong_arm), patch('bench.invoke', side_effect=fake), \
                        contextlib.redirect_stdout(io.StringIO()):
                    if wrong_arm:
                        with self.assertRaisesRegex(ValueError, f'SALM route: {route}'):
                            bench.main(args)
                        self.assertFalse((out / 'pairs.json').exists())
                    else:
                        bench.main(args)
                        rows = (out / 'runs.jsonl').read_text().splitlines()
                        self.assertEqual([json.loads(r)['routes'] for r in rows], [[], [route], [route], []])
                        result, = json.loads((out / 'pairs.json').read_text())
                        self.assertEqual(set(result['timings']), {'wall', 'prefill_s', 'decode_s'})

    def test_disabled_variants(self):
        for name, setting in bench.OVERRIDES.items():
            if name == 'mtp':
                continue
            with contextlib.redirect_stdout(io.StringIO()) as out:
                bench.main(self.args + ['--compare', name])
            a, b = out.getvalue().splitlines()
            self.assertNotIn(setting, a)
            self.assertIn(setting, b)
            self.assertEqual(b.replace(setting + ' ', ''), a)

    def test_paired_cli(self):
        args = self.args + ['--out', str(self.out), '--repeat', '2']
        for name in ['lily', 'nemo']:
            cli = self.root / name
            cli.write_text(f'''#!/usr/bin/env python3
import json, sys
with open({str(self.root / 'order')!r}, 'a') as log:
    print({name!r}, file=log)
assert '--format' in sys.argv
assert ('transcribe' in sys.argv) == ({name!r} == 'nemo')
print(json.dumps(dict(text='hello', words=[dict(word='hello', start=0, end=.5)],
                      timings={{'decode_s': .25}}, usage={{'completion_tokens': 2}})))
''')
            cli.chmod(0o700)
            args += ['--' + name, str(cli)]
        args += ['--model', str(self.wav), '--encoder', str(self.wav)]
        with patch('bench.nemo_lock', side_effect=tempfile.TemporaryFile), contextlib.redirect_stdout(io.StringIO()):
            bench.main(args)
        self.assertEqual((self.root / 'order').read_text().split(), ['lily', 'nemo', 'nemo', 'lily'])
        rows = [json.loads(line) for line in (self.out / 'runs.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['vs_nemo']['matched'], 1)
        self.assertEqual(rows[0]['truth']['wer'], 0)
        self.assertEqual(rows[0]['stages']['decode_s']['tokens_per_s'], 8)
        self.assertEqual(rows[0]['stages']['decode_s']['rtfx'], 4)
        self.assertNotIn('vs_nemo', rows[1])
        self.assertTrue((self.out / 'summary.json').is_file())


if __name__ == '__main__':
    unittest.main()
