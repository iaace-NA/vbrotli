"""Re-create the exact benchmark inputs from docs/bench/cpu-9950x3d/inputs_manifest.tsv (SHA-256 verified)."""
import csv, hashlib, os, sys
man, out, repo, match_dir = sys.argv[1:5]
ESC = {0x22: b'\\"', 0x5c: b'\\\\', 0x08: b'\\b', 0x0c: b'\\f', 0x0a: b'\\n', 0x0d: b'\\r', 0x09: b'\\t'}
def quote(b):
    o = bytearray(b'"')
    for ch in b:
        if ch in ESC: o += ESC[ch]
        elif ch < 0x20: o += b'\\u%04x' % ch
        else: o.append(ch)
    return bytes(o + b'"')
rows = list(csv.DictReader(open(man), delimiter='\t'))
bad = 0; jb = []
for r in rows:
    c, name = r['corpus'], r['name']
    if c == 'silesia': data = open(os.path.join(repo, 'tests/vectors/silesia', name), 'rb').read()
    elif c == 'web': data = open(os.path.join(repo, 'tests/vectors/web', name), 'rb').read()
    else:
        s = open(os.path.join(match_dir, 'match', name + '.json'), 'rb').read()
        t = open(os.path.join(match_dir, 'match-timeline', name + '.json'), 'rb').read()
        data = b'{"s":' + quote(s) + b',"t":' + quote(t) + b'}'
        if 150 * 1024 <= len(data) <= 800 * 1024: jb.append(name)
    if hashlib.sha256(data).hexdigest() != r['sha256']: bad += 1; print('MISMATCH', c, name); continue
    p = os.path.join(out, r['relpath']); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(data)
open(os.path.join(out, 'json-batch.txt'), 'w').write('\n'.join(sorted(jb)) + '\n')
print(len(rows), 'files; json-batch', len(jb), '; mismatches', bad)
