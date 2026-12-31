#!/usr/bin/env python3
"""Exercise a real loopback speech server with NeMo-Speech.cpp's public JFK WAV."""

import argparse
import base64
import http.client
import json
from pathlib import Path
import secrets


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path, help='test_files/asr/wav/test/jfk.wav')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--api-key-file', type=Path)
    args = parser.parse_args()
    audio = args.wav.read_bytes()
    key = args.api_key_file.read_text().strip() if args.api_key_file else None

    def request(path, body=None, mime=None, status=200, auth=True, stream=None):
        conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=120)
        headers = {'Content-Type': mime} if mime else {}
        if auth and key:
            headers['Authorization'] = f'Bearer {key}'
        try:
            conn.request('GET' if body is None else 'POST', path, body, headers)
            response = conn.getresponse()
            require(response.status == status, f'{path}: expected {status}, got {response.status}')
            if stream:
                require('text/event-stream' in response.getheader('Content-Type', ''), 'not SSE')
                events = []
                for line in response:
                    if not line.startswith(b'data:'):
                        continue
                    event = line[5:].strip().decode()
                    events.append(event)
                    if stream == 'disconnect' and event != '[DONE]':
                        choices = json.loads(event).get('choices', [])
                        if any(c['delta'].get('content') for c in choices):
                            response.close()
                            return events
                return events
            return response.read().decode()
        finally:
            conn.close()

    def upload(route, payload=audio, status=200, **fields):
        boundary = secrets.token_hex(16)
        parts = []
        for name, value in {'model': 'salm', **fields}.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="jfk.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
        parts.extend((payload, f'\r\n--{boundary}--\r\n'.encode()))
        return request('/v1/audio/' + route, b''.join(parts),
                       f'multipart/form-data; boundary={boundary}', status)

    request('/health', auth=False)
    if key:
        request('/v1/models', status=401, auth=False)
    models = json.loads(request('/v1/models'))['data']
    require(any(m['id'] == 'salm' for m in models), 'missing salm model')
    text = json.loads(upload('transcriptions'))['text']
    require('country' in text.lower(), 'unexpected JFK transcription')
    require(upload('transcriptions', response_format='text').strip() == text.strip(), 'text mismatch')
    detailed = json.loads(upload('transcriptions', response_format='verbose_json', diarization='true'))
    words = detailed['words']
    require(words and all(w['speaker'] == 1 and 0 <= w['start'] <= w['end'] <= 11.1 for w in words),
            'invalid speaker or word timing')
    for fmt in ('srt', 'vtt'):
        cues = upload('transcriptions', response_format=fmt)
        require('-->' in cues and 'country' in cues.lower(), f'invalid {fmt}')
    translated = json.loads(upload('translations', target_language='it', response_format='verbose_json'))
    require(translated['text'] and translated['task'] == 'translate', 'missing translation')
    require(json.loads(upload('diarizations', mode='offline'))['segments'], 'no speaker activity')
    part = {'type': 'input_audio', 'input_audio': {'format': 'wav', 'data': base64.b64encode(audio).decode()}}
    chat = {'model': 'salm', 'messages': [{'role': 'user', 'content': [part]}], 'word_timestamps': True}

    def complete(stream=None):
        return request('/v1/chat/completions', json.dumps(chat).encode(), 'application/json', stream=stream)

    expected = json.loads(complete())['choices'][0]['message']['content']
    chat.update(stream=True, stream_options={'include_usage': True})
    interrupted = complete('disconnect')
    require(interrupted and interrupted[-1] != '[DONE]', 'no content delta before disconnect')
    events = complete('full')
    require(events and events[-1] == '[DONE]', 'incomplete SSE stream')
    chunks = [json.loads(e) for e in events[:-1]]
    choices = [choice for c in chunks for choice in c['choices']]
    require(expected and ''.join(c['delta'].get('content', '') for c in choices) == expected,
            'SSE changed the transcript')
    require(any(c.get('usage') for c in chunks), 'missing SSE usage')
    print('Speech HTTP smoke passed: models, transcription, words, subtitles, translation, diarization and chat/SSE')


if __name__ == '__main__':
    main()
