#!/usr/bin/env python3
"""Copy verified smoke-100 item results into a new full output root (copy, never link/move) and verify hashes."""
import hashlib, json, shutil, sys
from pathlib import Path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(src, dst):
    src, dst = Path(src).resolve(), Path(dst).resolve()
    m = json.loads((src / 'run-manifest.json').read_text())
    if m.get('status') != 'complete' or m.get('requested') != 100:
        raise SystemExit('source smoke-100 not complete')
    (dst / 'items').mkdir(parents=True, exist_ok=False)
    log = []
    for f in sorted((src / 'items').glob('*.json')):
        r = json.loads(f.read_text())
        if r.get('status') != 'success':
            raise SystemExit(f'non-success source item {f.name}')
        t = dst / 'items' / f.name
        shutil.copy2(f, t)
        if sha(f) != sha(t):
            raise SystemExit(f'hash mismatch {f.name}')
        log.append({'file': f.name, 'sha256': sha(t)})
    if len(log) != 100:
        raise SystemExit(f'expected 100 items, copied {len(log)}')
    (dst / 'reuse-prefix.json').write_text(json.dumps({'source': str(src), 'items': log}, indent=1))
    print(f'copied+verified {len(log)} items {src} -> {dst}')

if __name__ == '__main__':
    main(*sys.argv[1:3])
