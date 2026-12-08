"""Export the exact pre-m7-baseline benchmark inputs (Silesia, web, packed match-v4/v5 sample) + a manifest.
Match pairs are packed like production JSON packer: JSON.stringify({s: match, t: timeline}). Inputs are read-only."""
import csv, hashlib, os, sys
bench_csv, out_dir, repo, match_dir = sys.argv[1:5]
rows = list(csv.DictReader(open(bench_csv)))
ref = {}  # (corpus, file) -> {q: (lib_bytes, lib_ms)}, plus meta
for r in rows:
    if r['file'] == 'TOTAL':
        continue
    d = ref.setdefault((r['corpus'], r['file']), {'sha': r['input_sha256'], 'n': int(r['input_bytes']), 'mode': r['lib_mode']})
    d[int(r['quality'])] = (r['lib_bytes'], r['lib_ms'])

ESC = {0x22: b'\\"', 0x5c: b'\\\\', 0x08: b'\\b', 0x0c: b'\\f', 0x0a: b'\\n', 0x0d: b'\\r', 0x09: b'\\t'}
def quote(b):
    out = bytearray(b'"')
    for ch in b:
        if ch in ESC: out += ESC[ch]
        elif ch < 0x20: out += b'\\u%04x' % ch
        else: out.append(ch)
    out += b'"'
    return bytes(out)

man = open(os.path.join(out_dir, 'manifest.tsv'), 'w')
man.write('corpus\tname\trelpath\tbytes\tsha256\tmode\tlocal_q9_bytes\tlocal_q10_bytes\tlocal_q11_bytes\tlocal_q9_ms\tlocal_q10_ms\tlocal_q11_ms\n')
bad = 0
for (corpus, name), d in sorted(ref.items()):
    if corpus == 'json-batch':
        continue
    if corpus == 'silesia':
        data = open(os.path.join(repo, 'tests/vectors/silesia', name), 'rb').read()
    elif corpus == 'web':
        data = open(os.path.join(repo, 'tests/vectors/web', name), 'rb').read()
    else:
        s = open(os.path.join(match_dir, 'match', name + '.json'), 'rb').read()
        t = open(os.path.join(match_dir, 'match-timeline', name + '.json'), 'rb').read()
        data = b'{"s":' + quote(s) + b',"t":' + quote(t) + b'}'
    sha = hashlib.sha256(data).hexdigest()
    if sha != d['sha'] or len(data) != d['n']:
        bad += 1; print('MISMATCH', corpus, name, len(data), d['n']); continue
    rel = os.path.join(corpus, name.replace('/', '__'))
    os.makedirs(os.path.dirname(os.path.join(out_dir, rel)), exist_ok=True)
    open(os.path.join(out_dir, rel), 'wb').write(data)
    man.write('\t'.join([corpus, name, rel, str(len(data)), sha, d['mode']] +
                        [d.get(q, ('', ''))[0] for q in (9, 10, 11)] + [d.get(q, ('', ''))[1] for q in (9, 10, 11)]) + '\n')
man.close()
jb = sorted({name for (corpus, name) in ref if corpus == 'json-batch'})
open(os.path.join(out_dir, 'json-batch.txt'), 'w').write('\n'.join(jb) + '\n')
print('exported', sum(1 for k in ref if k[0] != 'json-batch'), 'files;', len(jb), 'json-batch members; mismatches', bad)
