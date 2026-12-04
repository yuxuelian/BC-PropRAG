"""Extractive compression of frozen PropRAG reader context; no label inputs."""
import re


_ABBR = re.compile(
    r'\b(?:U\.S|U\.K|E\.U|U\.N|St|Mt|Ft|Mr|Mrs|Ms|Dr|Prof|Rev|Gen|Col|Lt|Sgt|Capt|'
    r'Gov|Sen|Rep|Pres|Jr|Sr|Inc|Ltd|Co|Corp|Bros|No|Nos|Vol|Op|ca|cf|vs|v|etc|al|'
    r'e\.g|i\.e|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Z])\.$'
)
_Q_STOP = {
    'what', 'when', 'where', 'which', 'who', 'whom', 'whose', 'why', 'how',
    'were', 'was', 'are', 'is', 'did', 'does', 'do', 'can', 'could', 'has', 'have', 'had', 'the', 'in', 'on', 'at', 'of', 'for', 'from', 'with'
}
_ENTITY_SAFE_CUE = re.compile(
    r'\d|\b(?:not|never|no|none|neither|nor|without|only|first|last|before|after|'
    r'earlier|later|oldest|youngest|older|younger|more|less|most|least|larger|smaller|'
    r'higher|lower|between|during|until|since|founded|born|died|agreed|joined|became|won|married)\b',
    re.I,
)


def _terms(text):
    return set(re.findall(r'\b\w{4,}\b', text.casefold()))


def _split_sentences_safe(body):
    raw = re.split(r'(?<=[.!?])\s+', body)
    if len(raw) <= 1:
        return raw
    merged = [raw[0]]
    for part in raw[1:]:
        if _ABBR.search(merged[-1]):
            merged[-1] = merged[-1] + ' ' + part
        else:
            merged.append(part)
    return merged


def _question_entities(question):
    spans = set()
    for m in re.finditer(r'\b[A-Z][\w.-]*(?:\s+[A-Z][\w.-]*)*\b', question):
        val = m.group(0).strip('.').casefold()
        if val not in _Q_STOP and len(val) >= 3:
            spans.add(val)
    return spans


def compact_passage_entity_safe(key, question, propositions, edge_entities=()):
    """Abbreviation-safe conservative selector preserving cues, path entities, and question entities."""
    title, sep, body = key.partition('\n')
    if not sep:
        return key
    sentences = _split_sentences_safe(body)
    if len(sentences) < 4:
        return key
    retain = {0, len(sentences) - 1}
    q_terms = _terms(question)
    ent_needles = {e.casefold() for e in edge_entities if e and len(e) >= 3} | _question_entities(question)
    words = [_terms(t) for t in sentences]
    for i, sentence in enumerate(sentences):
        low = sentence.casefold()
        if _ENTITY_SAFE_CUE.search(sentence):
            retain.add(i)
        if any(ent in low for ent in ent_needles):
            retain.add(i)
        if len(words[i] & q_terms) >= 2:
            retain.add(i)
    for query in (q_terms, *(_terms(p) for p in propositions)):
        i = max(range(len(words)), key=lambda j: (len(words[j] & query), -j))
        if words[i] & query:
            retain.add(i)
    if len(retain) >= len(sentences):
        return key
    return title + '\n' + ' '.join(sentences[i] for i in sorted(retain))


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
    edge_ents = {k: set() for k in keys}
    for path in paths:
        for left, right, edge in zip(path['proposition_keys'], path['proposition_keys'][1:], path['connections']):
            ecs = edge.get('entity_connections')
            if not ecs:
                continue
            lhs = selected & sources.get(left, set())
            rhs = selected & sources.get(right, set())
            if lhs and rhs:
                ents = {ec.get('entity1', '') for ec in ecs} | {ec.get('entity2', '') for ec in ecs}
                for k in lhs:
                    signals[k].append(left.removeprefix('proposition-'))
                    edge_ents[k].update(ents)
                for k in rhs:
                    signals[k].append(right.removeprefix('proposition-'))
                    edge_ents[k].update(ents)
    if selector == 'entity_safe':
        return [
            k if i < protect_top or not signals[k] else compact_passage_entity_safe(k, question, signals[k], edge_ents[k])
            for i, k in enumerate(keys)
        ]
    fn = compact_passage_conservative if selector == 'conservative' else compact_passage
    return [k if i < protect_top or not signals[k] else fn(k, question, signals[k]) for i, k in enumerate(keys)]
