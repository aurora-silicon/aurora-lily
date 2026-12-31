"""Dependency-free speech metrics; references are always the first argument."""

import math
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher


def tokens(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(c if c.isalnum() else ' ' for c in text if c not in "'’ʼ").split()


def edits(ref, hyp):
    # Myers' bit vectors keep exact Levenshtein practical even on full calls.
    if not ref:
        return len(hyp)
    masks = defaultdict(int)
    for i, word in enumerate(ref):
        masks[word] |= 1 << i
    positive, negative, score = -1, 0, len(ref)
    last = 1 << (score - 1)
    for word in hyp:
        equal = masks.get(word, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & last) - bool(minus & last)
        plus = (plus << 1) | 1
        negative = plus & vertical
        positive = (minus << 1) | ~(vertical | plus)
    return score


def assignment(cost):
    """Hungarian minimum cost on a square matrix, with 0 the dummy column."""
    n = len(cost)
    u, v, row, prev = [[0] * (n + 1) for _ in range(4)]
    for i in range(1, n + 1):
        row[0] = i
        j = 0
        slack = [math.inf] * (n + 1)
        used = set()
        while row[j]:
            used.add(j)
            r = row[j]
            for k in range(1, n + 1):
                if k not in used:
                    d = cost[r - 1][k - 1] - u[r] - v[k]
                    if d < slack[k]:
                        slack[k], prev[k] = d, j
            delta, nxt = min((slack[k], k) for k in range(1, n + 1) if k not in used)
            for k in range(n + 1):
                if k in used:
                    u[row[k]] += delta
                    v[k] -= delta
                else:
                    slack[k] -= delta
            j = nxt
        while j:
            row[j] = row[prev[j]]
            j = prev[j]
    return -v[0]


def streams(words):
    result = defaultdict(list)
    for word in words:
        result[word.get('speaker')].extend(tokens(word['word']))
    return list(result.values())


def cp_edits(ref, hyp):
    a, b = streams(ref), streams(hyp)
    n = max(len(a), len(b))
    a += [[]] * (n - len(a))
    b += [[]] * (n - len(b))
    return assignment([[edits(x, y) for y in b] for x in a])


def chrf(ref, hyp):
    # Sentence chrF2: case sensitive, omit whitespace and unavailable orders.
    def grams(text, n):
        s = ''.join(text.split())
        return Counter(s[i:i + n] for i in range(len(s) - n + 1))

    precision, recall = [], []
    for n in range(1, 7):
        a, b = grams(ref, n), grams(hyp, n)
        if a and b:
            common = sum((a & b).values())
            precision.append(common / sum(b.values()))
            recall.append(common / sum(a.values()))
    p, r = sum(precision), sum(recall)
    return 500 * p * r / ((4 * p + r) * len(precision)) if p + r else 0.0


def timed(words):
    return [(t, w['start'], w['end']) for w in words for t in tokens(w['word'])
            if w.get('start') is not None and w.get('end') is not None]


def timestamps(ref, hyp):
    # Compare identical tokens in order, never zip by index after an insertion.
    a, b = timed(ref), timed(hyp)
    if not a:
        return {}
    matcher = SequenceMatcher(None, [w[0] for w in a], [w[0] for w in b], autojunk=False)
    matched = [(a[i + k], b[j + k]) for i, j, n in matcher.get_matching_blocks()
               for k in range(n)]
    result = {'timed_ref': len(a), 'matched': len(matched)}
    if matched:
        for index, key in [(1, 'start_mae_s'), (2, 'end_mae_s')]:
            result[key] = sum(abs(x[index] - y[index]) for x, y in matched) / len(matched)
    return result


def score(ref, hyp, translation=False):
    a, b = tokens(ref['text']), tokens(hyp['text'])
    errors = edits(a, b)
    result = {'ref_tokens': len(a), 'errors': errors, 'wer': errors / len(a) if a else None}
    if translation:
        result['chrf2'] = chrf(ref['text'], hyp['text'])
        return result
    words, predicted = ref.get('words', []), hyp.get('words', [])
    if words and all(w.get('speaker') is not None for w in words):
        n = sum(map(len, streams(words)))
        if n:
            result.update(cp_ref_tokens=n, cp_errors=cp_edits(words, predicted))
            result['cpwer'] = result['cp_errors'] / n
    result.update(timestamps(words, predicted))
    return result


def diagnostics(hyp, duration):
    words = hyp.get('words', [])
    bad = backwards = 0
    last = 0
    for w in words:
        start, end = w.get('start'), w.get('end')
        if start is None or end is None or not 0 <= start <= end <= duration + 0.001:
            bad += 1
        else:
            backwards += start < last
            last = start
    segments = hyp.get('segments', [])
    slots = {s['speaker'] for s in segments}
    return {'words': len(words), 'invalid_times': bad, 'backwards_starts': backwards,
            'segments': len(segments),
            'unknown_slots': sum(w.get('speaker_slot') is not None and w['speaker_slot'] not in slots
                                 for w in words),
            'unlabelled': sum(w.get('speaker') is None for w in words),
            'words_match_text': tokens(' '.join(w['word'] for w in words)) == tokens(hyp['text'])}
