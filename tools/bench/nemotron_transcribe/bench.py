"""Run alternating speech CLI trials, preserving transcripts and paired scores."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import pwd
import re
import shlex
import statistics
import subprocess
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

from metrics import diagnostics, score, tokens

ROOT = Path(__file__).resolve().parents[3]
MODELS = Path.home() / 'models/nemotron-transcribe'
PREFIX = 'NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-'
NEMO = Path.home() / 'github.com/NVIDIA/NeMo-Speech.cpp'
JFK = ('And so my fellow Americans ask not what your country can do for you '
       'ask what you can do for your country')


# Unset every measured knob on both sides before enabling one override.
OVERRIDES = {
    'mtp': 'LILY_NEMOTRON_TRANSCRIBE_MTP=1',
    'grouped-off': 'LILY_RELU2_GROUPED=0',
    'int8-off': 'LILY_INT8_MOE=0',
    'staged-off': 'LILY_MAMBA2_STAGED=0',
    'fa-off': 'LILY_FA_D128=0',
}


def reference(path):
    if path.suffix == '.nlp':
        with path.open(encoding='utf-8-sig') as f:
            words = [{'word': r['token'], 'speaker': r['speaker'] or None,
                      'start': float(r['ts']) if r['ts'] else None,
                      'end': float(r['endTs']) if r['endTs'] else None}
                     for r in csv.DictReader(f, delimiter='|', quoting=csv.QUOTE_NONE)]
    else:
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            return data
        # AMI excerpt times describe turns, not individual words.
        words = [{'word': r['words'], 'speaker': r['speaker']}
                 for r in sorted(data, key=lambda row: row['start_time'])]
    return {'text': ' '.join(w['word'] for w in words), 'words': words}


def cases(args):
    if not args.manifest:
        files = args.nemo_root / 'test_files'
        yield dict(id='jfk', dataset='jfk', audio=files / 'asr/wav/test/jfk.wav',
                   language='en', truth={'text': JFK})
        ami = files / 'diar/ami_en2002d_2132.wav'
        yield dict(id='ami', dataset='ami', audio=ami, language='en', diarize=True,
                   truth=reference(ami.with_suffix('.json')))
    for path in args.manifest or []:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item['audio'] = (path.parent / item['audio']).resolve()
            if 'reference' in item:
                item['truth'] = reference(path.parent / item.pop('reference'))
            elif 'text' in item:
                item['truth'] = {'text': item.pop('text')}
            else:
                raise ValueError(f"missing reference: {item['id']}")
            yield item
    if args.long:
        yield dict(id='long', dataset='long', audio=args.long.resolve(), language=args.long_language)


def command(args, item, engine):
    lily = engine != 'nemo'
    audio = str(item['audio'])
    cmd = ([str(args.lily), '--encoder', str(args.encoder), '--context', str(args.context)]
           if lily else [str(args.nemo), 'transcribe', audio, '--salm-encoder', str(args.encoder),
                         '--device', args.nemo_device])
    cmd += ['--model', str(args.model), '--format', 'json']
    if item.get('language'):
        cmd += ['--language', item['language']]
    if item.get('target_language'):
        if item.get('diarize'):
            raise ValueError('translation cannot be diarized')
        cmd += (['--task', 'translate', '--target-language'] if lily else ['--translate-to'])
        cmd.append(item['target_language'])
    else:
        cmd.append('--timestamps' if lily else '--word-times')
        if item.get('diarize'):
            cmd.append('--diarize')
    if lily:
        cmd.append(audio)
    if args.compare:
        env = ['env', '-u', 'LILY_TRANSCRIBE_MTP_STATS']
        for setting in OVERRIDES.values():
            env += ['-u', setting.split('=')[0]]
        if args.compare == 'mtp':
            env.append('LILY_TRANSCRIBE_MTP_STATS=1')
        else:
            env.append('LILY_TRANSCRIBE_TRACE_ROUTES=1')
        if engine != 'lily':
            env.append(OVERRIDES[engine])
        return env + cmd
    return cmd


def nemo_lock():
    # The standalone reference has no lily lock. Only support the regular
    # Linux home + machine-id layout in src/instance.rs; fail closed elsewhere.
    uid = os.getuid()
    home = Path(pwd.getpwuid(uid).pw_dir)
    host = Path('/etc/machine-id').read_text().strip().lower()
    if not re.fullmatch('[0-9a-f]{32}', host) or home.stat().st_uid != uid:
        raise ValueError('NeMo comparison needs a regular Linux home and machine-id')
    directory = home / '.cache/lily'
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != uid or directory.stat().st_mode & 0o022:
        raise ValueError('unsafe lily lock directory')
    fd = os.open(directory / f'instance.{host}.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, 'r+')


def invoke(cmd, engine, stem, timeout):
    env = os.environ.copy()
    lock = None
    if engine == 'nemo':
        env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [str(Path(cmd[0]).resolve().parent),
                                                               env.get('LD_LIBRARY_PATH')]))
        lock = nemo_lock()
    try:
        if lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('lily instance lock busy; retry later', file=sys.stderr)
                sys.exit(75)
        with Path(f'{stem}.json').open('wb') as stdout, Path(f'{stem}.log').open('wb') as stderr:
            start = time.monotonic()
            proc = subprocess.run(cmd, stdout=stdout, stderr=stderr, env=env, timeout=timeout,
                                  pass_fds=(lock.fileno(),) if lock else ())
            wall = time.monotonic() - start
    finally:
        if lock:
            lock.close()
    if proc.returncode:
        print(f'{engine} exited {proc.returncode}; see {stem}.log', file=sys.stderr)
        sys.exit(proc.returncode)
    return json.loads(Path(f'{stem}.json').read_text()), wall


def speed(seconds, duration):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f'invalid timing: {seconds}')
    return dict(seconds=seconds, rtf=seconds / duration, rtfx=duration / seconds if seconds else None)


def comparison_evidence(variant, engine, path):
    log = path.read_text(errors='replace')
    if variant == 'mtp':
        counts = re.findall(r'^SALM MTP: drafted=(\d+) accepted=(\d+)$', log, re.MULTILINE)
        if engine == 'lily':
            if counts:
                raise ValueError(f'unexpected MTP statistics in default arm: {path}')
            return {}
        if not counts:
            raise ValueError(f'no MTP statistics; check the model and device: {path}')
        if any(int(d) == 0 for d, _ in counts):
            raise ValueError(f'MTP drafted zero tokens: {path}')
        return dict(mtp=[dict(drafted=int(d), accepted=int(a)) for d, a in counts])

    routes = re.findall(r'^SALM route: (\w+)$', log, re.MULTILINE)
    route = variant.removesuffix('-off')
    if (route in routes) != (engine == 'lily'):
        status = 'unexpected' if route in routes else 'missing'
        raise ValueError(f'{status} SALM route: {route} in {path}')
    return dict(routes=routes)


def spread(values):
    return dict(median=statistics.median(values), min=min(values), max=max(values))


def comparisons(rows):
    # Never pool timings across clips, even if they share a dataset.
    by_case = defaultdict(dict)
    for row in rows:
        trials = by_case[row['id']]
        trials.setdefault(row['trial'], {})[row['engine']] = dict(row['stages'], wall=row['wall'])
    for case, trials in by_case.items():
        first = next(iter(trials.values()))
        variant, = first.keys() - {'lily'}
        metrics = {}
        decoder = ['decoder_s'] if variant == 'mtp' else ['prefill_s', 'decode_s']
        for stage in ['wall', 'encode_s', *decoder, 'inference_s']:
            a, b = [[pair[arm].get(stage, {}).get('seconds') for pair in trials.values()]
                    for arm in ('lily', variant)]
            if not all(a) or not all(b):
                continue
            ratios = [x / y for x, y in zip(a, b)]
            metrics[stage] = dict(default_s=spread(a), variant_s=spread(b),
                                  speedup=spread(ratios), variant_wins=sum(r > 1 for r in ratios))
        yield dict(id=case, variant=variant, pairs=len(trials), timings=metrics)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset'], row['engine']].append(row)
    summary = []
    for (dataset, engine), runs in groups.items():
        result = dict(dataset=dataset, engine=engine, runs=len(runs),
                      rtf=sum(r['wall']['seconds'] for r in runs) / sum(r['duration'] for r in runs))
        for against in ('truth', 'vs_nemo', 'vs_default'):
            scores = [r[against] for r in runs if against in r]
            if not scores:
                continue
            stats = {}
            for prefix in ('', 'cp_'):
                n = sum(s.get(prefix + 'ref_tokens', 0) for s in scores)
                if n:
                    key = 'cpwer' if prefix else 'wer'
                    stats[key] = sum(s.get(prefix + 'errors', 0) for s in scores) / n
            values = [s['chrf2'] for s in scores if 'chrf2' in s]
            if values:
                stats['mean_chrf2'] = statistics.mean(values)
            result[against] = stats
        stages = defaultdict(list)
        for r in runs:
            for key, timing in r['stages'].items():
                stages[key].append(timing['rtf'])
        if stages:
            result['median_stage_rtf'] = {k: statistics.median(v) for k, v in stages.items()}
        summary.append(result)
    return summary


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, action='append', help='JSONL instead of JFK and AMI; repeatable')
    p.add_argument('--long', type=Path, help='append a WAV for parity only')
    p.add_argument('--long-language', default='en')
    p.add_argument('--only', action='append', help='case ID; repeatable')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--engine', choices=['both', 'lily', 'nemo'], default='both')
    mode.add_argument('--compare', choices=OVERRIDES,
                      help='pair default lily with one variant; one extra unscored warmup pair')
    p.add_argument('--repeat', type=int, help='measured trials (default 4 with --compare, else 1)')
    p.add_argument('--timeout', type=float, default=3600)
    p.add_argument('--lily', type=Path, default=ROOT / 'target/release-test/lily-transcribe')
    p.add_argument('--nemo-root', type=Path, default=NEMO)
    p.add_argument('--nemo', type=Path)
    p.add_argument('--nemo-device', default='cpu')
    p.add_argument('--model', type=Path, default=MODELS / (PREFIX + 'IQ4_NL.gguf'))
    p.add_argument('--encoder', type=Path, default=MODELS / (PREFIX + 'Encoder-F16.gguf'))
    p.add_argument('--context', type=int, default=73728)
    p.add_argument('--out', type=Path, help='new directory; omit for dry run')
    args = p.parse_args(argv)
    args.nemo = args.nemo or args.nemo_root / 'build/cpu-server/bin/nemo-speech'
    engines = ['lily', 'nemo'] if args.engine == 'both' else [args.engine]
    if args.compare:
        engines = ['lily', args.compare]
    if args.repeat is None:
        args.repeat = 4 if args.compare else 1
    items = [c for c in cases(args) if not args.only or c['id'] in args.only]
    ids = {c['id'] for c in items}
    if not 1 <= args.context <= 73728:
        p.error('context must be in 1..73728')
    if (not items or len(ids) != len(items) or set(args.only or []) - ids
            or args.repeat < 1 or args.timeout <= 0):
        p.error('check unique case IDs, --only filters, repeat count and timeout')
    for item in items:
        if not re.fullmatch('[A-Za-z0-9_-]+', item['id']) or not item['dataset']:
            p.error('need safe case ID and dataset')
        if 'truth' in item and not tokens(item['truth']['text']):
            p.error(f"empty reference: {item['id']}")
        with wave.open(str(item['audio'])) as f:
            item['duration'] = f.getnframes() / f.getframerate()
        if not item['duration']:
            p.error('empty WAV')
        item['commands'] = {e: command(args, item, e) for e in engines}
        if not args.out:
            for cmd in item['commands'].values():
                print(shlex.join(cmd))
    if not args.out:
        return
    binaries = {e: args.nemo if e == 'nemo' else args.lily for e in engines}
    for path in (args.model, args.encoder, *binaries.values()):
        if not path.is_file():
            p.error(f'missing file: {path}')
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for item in items:
        item['sha256'] = digest(item['audio'])
    plan = dict(cases=items, args=vars(args), binaries={e: digest(path) for e, path in binaries.items()},
                model_bytes=[m.stat().st_size for m in (args.model, args.encoder)])
    (args.out / 'plan.json').write_text(json.dumps(plan, default=str, indent=2))
    rows = []
    with (args.out / 'runs.jsonl').open('w') as report:
        for item in items:
            duration = item['duration']
            for trial in range(0 if args.compare else 1, args.repeat + 1):
                pair = {}
                for engine in engines if trial % 2 else reversed(engines):
                    stem = args.out / f"{item['id']}-{trial}-{engine}"
                    print(stem, flush=True)
                    pair[engine] = invoke(item['commands'][engine], engine, stem, args.timeout)
                for engine, (hyp, wall) in pair.items():
                    row = dict(id=item['id'], dataset=item['dataset'], engine=engine, trial=trial,
                               duration=duration, wall=speed(wall, duration),
                               stages={k: speed(v, duration) for k, v in hyp.get('timings', {}).items()},
                               usage=hyp.get('usage'), finish_reason=hyp.get('finish_reason'))
                    if args.compare:
                        log = args.out / f"{item['id']}-{trial}-{engine}.log"
                        row.update(comparison_evidence(args.compare, engine, log))
                    if args.compare == 'mtp':
                        # MTP moves the last prompt token from prefill to decode.
                        stages = row['stages']
                        if not {'prefill_s', 'decode_s'} <= stages.keys():
                            raise ValueError(f'missing decoder timings: {log}')
                        seconds = stages.pop('prefill_s')['seconds'] + stages.pop('decode_s')['seconds']
                        stages['decoder_s'] = speed(seconds, duration)
                    for key, count in [('prefill_s', 'prompt_tokens'), ('decode_s', 'completion_tokens')]:
                        timing = row['stages'].get(key)
                        usage = row['usage'] or {}
                        if timing and timing['seconds'] and count in usage:
                            timing['tokens_per_s'] = usage[count] / timing['seconds']
                    translation = bool(item.get('target_language'))
                    if not translation:
                        row['alignment'] = diagnostics(hyp, duration)
                    if 'truth' in item:
                        row['truth'] = score(item['truth'], hyp, translation)
                    if engine == 'lily' and 'nemo' in pair:
                        row['vs_nemo'] = score(pair['nemo'][0], hyp, translation)
                        row['wall_speedup'] = pair['nemo'][1] / wall
                    if args.compare:
                        row['warmup'] = trial == 0
                        if engine != 'lily':
                            baseline = pair['lily'][0]
                            row['vs_default'] = score(baseline, hyp, translation)
                            row['matches_default'] = {k: hyp.get(k) == baseline.get(k)
                                                      for k in ('text', 'words', 'segments', 'usage',
                                                                'finish_reason')}
                    print(json.dumps(row, allow_nan=False), file=report, flush=True)
                    if trial:
                        rows.append(row)
    if args.compare:
        results = json.dumps(list(comparisons(rows)), indent=2, allow_nan=False)
        (args.out / 'pairs.json').write_text(results + '\n')
    summary = json.dumps(summarize(rows), indent=2, allow_nan=False)
    (args.out / 'summary.json').write_text(summary + '\n')
    print(summary)


if __name__ == '__main__':
    main()
