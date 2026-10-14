"""Compare development runs on the validation windows (last quarter of the source period)."""
import json, sys
for r in sys.argv[1:]:
    rows = {}
    for l in open(f'runs/{r}.out'):
        p = l.split(' ', 1)
        if p[0].isdigit() and p[1].startswith('{'):
            rows[int(p[0])] = json.loads(p[1])
    for s, d in sorted(rows.items()):
        print(f'{r:16s} {s:5d} ' + ' | '.join(m + ' ' + '/'.join(f'{d[e][m][-1]:.3f}' for e in ('0', '3', '6')) for m in d['0']))
    if len(sys.argv) < 4 and rows:
        s = max(rows); print('   nets nll e0', rows[s]['0']['nll'][:-1], '\n   nets nll e6', rows[s]['6']['nll'][:-1])
