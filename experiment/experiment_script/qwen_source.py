"""Read-only Qwen OpenIE source binding; never infer or mutate the source."""
import hashlib
import json
from pathlib import Path

SOURCE_ROOT = Path('/home/kaibo/DCF-RAG/jcr-dense-only/experiment/shared/02_indexs')
MODEL = 'Qwen3.5-9B-AWQ-4bit'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_source(dataset, corpus_path):
    root = SOURCE_ROOT / dataset
    seal_path = root / 'SEALED.json'
    seal = json.loads(seal_path.read_text())
    if seal['dataset'] != dataset:
        raise ValueError('source dataset mismatch')
    manifest_rel = seal['native_index_manifest']
    manifest = json.loads((root / manifest_rel).read_text())
    identity = manifest['openie']['identity']
    if identity['model_name'] != MODEL:
        raise ValueError('source must be the sealed Qwen producer, not a legacy producer')
    rel = str(Path(manifest_rel).parent / 'openie_state.json')
    inventory = {x['path']: x for x in seal['files']}
    for name in (manifest_rel, rel):
        p = root / name
        if not p.is_file() or p.is_symlink() or p.stat().st_mode & 0o222:
            raise ValueError('missing/writable/symlink source artifact')
        if digest(p) != inventory[name]['sha256']:
            raise ValueError('source seal hash mismatch')
    payload = json.loads((root / rel).read_text())
    if payload['provenance']['identity'] != identity:
        raise ValueError('source OpenIE identity mismatch')
    corpus = [json.loads(l)['content'] for l in Path(corpus_path).read_text().splitlines() if l.strip()]
    rows = payload['docs']
    if len(corpus) != len(set(corpus)) or len(rows) != len(corpus) or {d['passage'] for d in rows} != set(corpus):
        raise ValueError('source corpus coverage mismatch')
    if any(not isinstance(d['extracted_entities'], list) or not all(isinstance(e, str) for e in d['extracted_entities'])
           or not all(isinstance(t, (list, tuple)) and len(t) == 3 and all(isinstance(v, str) for v in t)
                      for t in d['extracted_triples']) for d in rows):
        raise ValueError('malformed OpenIE fields')
    binding = {'schema': 'qwen-openie-source-v1', 'model': MODEL, 'dataset': dataset,
               'corpus_sha256': digest(corpus_path), 'source_seal_sha256': digest(seal_path),
               'source_manifest_sha256': digest(root / manifest_rel), 'source_openie_sha256': digest(root / rel),
               'source_openie': str(root / rel), 'source_seal': str(seal_path), 'identity': identity,
               'passages': len(rows), 'extraction_calls': 0}
    return corpus, rows, binding


def validate_binding(binding, dataset):
    if binding.get('schema') != 'qwen-openie-source-v1' or binding.get('model') != MODEL or binding.get('dataset') != dataset:
        raise ValueError('missing or incompatible Qwen source binding; legacy index cannot be used')
    root = SOURCE_ROOT / dataset
    seal = json.loads((root / 'SEALED.json').read_text())
    source = root / Path(seal['native_index_manifest']).parent / 'openie_state.json'
    if digest(root / 'SEALED.json') != binding['source_seal_sha256'] or digest(source) != binding['source_openie_sha256']:
        raise ValueError('Qwen source fingerprint changed')
    return True


def install_batched_stores(rag, batch=4096):
    """Bound unpublished embedding work to one batch; stores skip existing text IDs."""
    for name in ('chunk_embedding_store', 'entity_embedding_store', 'fact_embedding_store', 'proposition_embedding_store'):
        store = getattr(rag, name, None)
        if store is None:
            continue
        original = store.insert_strings
        def insert(texts, _original=original):
            texts = list(dict.fromkeys(texts))
            for start in range(0, len(texts), batch):
                _original(texts[start:start + batch])
        store.insert_strings = insert
