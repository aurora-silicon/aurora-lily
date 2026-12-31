"""Fetch only bounded archive prefixes and convert selected speech to mono PCM."""

import argparse
import io
import json
import subprocess
import tarfile
import wave
from pathlib import Path

FLEURS = ('https://huggingface.co/datasets/google/fleurs/resolve/'
          '70bb2e84b976b7e960aa89f1c648e09c59f894dd/data')
LIBRI = 'https://www.openslr.org/resources/12/test-clean.tar.gz'
CLIPS = {'it_it': ['10000151032537989529.wav', '10037759924455051213.wav'],
         'en_us': ['10197164397713068203.wav', '10233995782544396174.wav']}


def fetch(url, prefix=False):
    limit = 4 * 1024 * 1024
    cmd = ['curl', '-fsSL', '--max-time', '90', '--max-filesize', str(limit)]
    if prefix:
        cmd += ['--range', f'0-{limit - 1}']
    return subprocess.check_output(cmd + [url])


def members(url, names):
    # Never extract paths or retain the rest of the corpus. Stop before the
    # truncated archive tail; fail if an upstream layout change moves a clip.
    result = {}
    with tarfile.open(fileobj=io.BytesIO(fetch(url, True)), mode='r|gz') as archive:
        for entry in archive:
            if entry.name in names and entry.isfile() and entry.size < 2_000_000:
                result[entry.name] = archive.extractfile(entry).read()
                if result.keys() == set(names):
                    return result
    raise ValueError(f'missing clips from {url}')


def pcm(path, audio):
    subprocess.run(['ffmpeg', '-v', 'error', '-n', '-i', 'pipe:0', '-ac', '1', '-ar', '16000',
                    '-c:a', 'pcm_s16le', str(path)], input=audio, check=True)


def prepare(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f'need empty output directory: {out}')
    rows = {}
    for locale in CLIPS:
        lines = fetch(f'{FLEURS}/{locale}/test.tsv').decode().splitlines()
        rows[locale] = [line.split('\t')[:3] for line in lines]
    cases = []
    for locale, names in CLIPS.items():
        other = 'en_us' if locale == 'it_it' else 'it_it'
        lang = locale[:2]
        audio = members(f'{FLEURS}/{locale}/audio/test.tar.gz', ['test/' + n for n in names])
        for name in names:
            sid, _, text = next(row for row in rows[locale] if row[1] == name)
            translation = next(r[2] for r in rows[other] if r[0] == sid)
            key = f'fleurs-{lang}-{sid}'
            pcm(out / (key + '.wav'), audio['test/' + name])
            case = dict(id=key, dataset=f'fleurs-{lang}', audio=key + '.wav', language=lang,
                        text=text, source=name)
            cases.append(case)
            cases.append(dict(case, id=key + '-' + other[:2], dataset=f'translate-{lang}-{other[:2]}',
                              target_language=other[:2], text=translation))
    root = 'LibriSpeech/test-clean/6930/75918/6930-75918'
    keys = [f'6930-75918-{i:04}' for i in [0, 2, 4, 5, 6, 7]]
    transcript = root + '.trans.txt'
    data = members(LIBRI, [transcript] + [root + '-' + k[-4:] + '.flac' for k in keys])
    texts = dict(line.split(' ', 1) for line in data[transcript].decode().splitlines())
    for key in keys:
        pcm(out / (key + '.wav'), data[root + '-' + key[-4:] + '.flac'])
        cases.append(dict(id=key, dataset='librispeech-test-clean', audio=key + '.wav',
                          language='en', text=texts[key]))
    # A repeatable long-form stress case, not an independent quality sample.
    clips = [c for c in cases if c['language'] == 'en' and 'target_language' not in c] * 4
    with wave.open(str(out / 'long.wav'), 'wb') as dest:
        dest.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        for clip in clips:
            with wave.open(str(out / clip['audio'])) as src:
                dest.writeframes(src.readframes(src.getnframes()))
            dest.writeframes(bytes(8000))
    cases.append(dict(id='long', dataset='long', audio='long.wav', language='en',
                      text=' '.join(c['text'] for c in clips)))
    (out / 'cases.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cases))
    (out / 'SOURCES.txt').write_text(
        f'Google FLEURS test it_it and en_us, CC BY 4.0: {FLEURS}\n'
        'Source files and aligned sentence IDs in cases.jsonl.\n'
        f'LibriSpeech ASR corpus, Panayotov et al., CC BY 4.0: {LIBRI}\n'
        'https://creativecommons.org/licenses/by/4.0/\n'
        'Audio converted to 16 kHz mono PCM; long.wav concatenates English clips four times '
        'with 250 ms silence after each.\n')
    print(out / 'cases.jsonl')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path.home() / 'models/nemotron-transcribe/eval')
    prepare(parser.parse_args().out)
