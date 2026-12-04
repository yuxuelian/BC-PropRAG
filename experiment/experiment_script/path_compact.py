"""Extractive compression of frozen PropRAG reader context; no label inputs."""
import re


def _terms(text):
    return set(re.findall(r'\b\w{4,}\b', text.casefold()))


def compact_passage_conservative(key, question, propositions):
    """Keep cues and linked sentences, plus the first and last sentences."""
    title, sep, body = key.partition('\n')
    if not sep:
        return key
    sentences = re.split(r'(?<=[.!?])\s+', body)
    if len(sentences) < 4:
        return key
    retain = {0, len(sentences) - 1}
    cue = re.compile(r'\d|\b(?:not|never|only|first|last|before|after|earlier|later|more|less|between|during|until|since)\b', re.I)
    for i, sentence in enumerate(sentences):
        if cue.search(sentence):
            retain.add(i)
    words = [_terms(t) for t in sentences]
    for query in (_terms(question), *(_terms(p) for p in propositions)):
        i = max(range(len(words)), key=lambda j: (len(words[j] & query), -j))
        if words[i] & query:
            retain.add(i)
    if len(retain) >= len(sentences):
        return key
    return title + '\n' + ' '.join(sentences[i] for i in sorted(retain))


def compact_passage(key, question, propositions):
    """Keep title, lead and sentences relevant to the query or linked facts."""
    title, sep, body = key.partition('\n')
    if not sep:
        return key
    sentences = re.split(r'(?<=[.!?])\s+', body)
    if len(sentences) < 4:
        return key
    def terms(text):
        return set(re.findall(r'\b\w{4,}\b', text.casefold()))
    queries = [terms(question), *(terms(p) for p in propositions)]
    words = [terms(t) for t in sentences]
    retain = {0}
    for q in queries:
        i = max(range(len(words)), key=lambda j: (len(words[j] & q), -j))
        if words[i] & q:
            retain.add(i)
    if len(retain) < 2:
        return key
    return title + '\n' + ' '.join(sentences[i] for i in sorted(retain))


def compact_context(keys, question, paths, sources, selector='v1', protect_top=0):
    selected = set(keys)
    signals = {k: [] for k in keys}
    for path in paths:
        for left, right, edge in zip(path['proposition_keys'], path['proposition_keys'][1:], path['connections']):
            if not edge.get('entity_connections'):
                continue
            lhs = selected & sources.get(left, set())
            rhs = selected & sources.get(right, set())
            if lhs and rhs:
                for k in lhs:
                    signals[k].append(left.removeprefix('proposition-'))
                for k in rhs:
                    signals[k].append(right.removeprefix('proposition-'))
    fn = compact_passage_conservative if selector == 'conservative' else compact_passage
    return [k if i < protect_top or not signals[k] else fn(k, question, signals[k]) for i, k in enumerate(keys)]
