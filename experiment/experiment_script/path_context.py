"""Select source passages that jointly cover adjacent facts in retrieved paths."""
from collections import defaultdict


def provenance(openie_docs):
    result = defaultdict(set)
    for row in openie_docs:
        for prop in row['propositions']:
            result['proposition-' + prop['text']].add('chunk-' + row['passage'])
    return result


def select_context(ranking, paths, sources, budget):
    """Move at most one deeper source into context for a linked missing hop.

    The retained anchor must have a source in the current context. An edge
    without a recorded entity connection cannot justify replacing a passage.
    """
    ranking = list(dict.fromkeys(ranking))
    if budget < 0 or budget > len(ranking):
        raise ValueError('invalid passage budget')
    context = ranking[:budget]
    if budget < 2:
        return context
    selected = set(context)
    for path in paths:
        keys = path['proposition_keys']
        for left, right, edge in zip(keys, keys[1:], path['connections']):
            if not edge.get('entity_connections'):
                continue
            left_docs, right_docs = sources.get(left, set()), sources.get(right, set())
            for anchors, missing in ((left_docs, right_docs), (right_docs, left_docs)):
                if not anchors & selected or missing & selected:
                    continue
                addition = next((d for d in ranking[budget:] if d in missing), None)
                victim = next((i for i in range(budget - 1, 0, -1) if context[i] not in anchors), None)
                if addition is not None and victim is not None:
                    context[victim] = addition
                    return context
    return context
