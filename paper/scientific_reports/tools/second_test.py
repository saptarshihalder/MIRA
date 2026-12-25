"""Numbers and tables of the second test for the paper: values(folder) reads analysis.json (analyze_second.py) and explore.json (explore.py). Called by make_results.py."""
import json, math
from pathlib import Path

LOST = (0, 3, 6, 9); WORD = {0: 'zero', 3: 'three', 6: 'six', 9: 'nine'}


def values(R, fmt):
    """R: folder of the results; fmt: the helpers f, pv, big, table, NET, span of make_results.py"""
    f, pv, big, table, NET, span = (fmt[k] for k in ('f', 'pv', 'big', 'table', 'NET', 'span')); V = {}; E = json.loads((R / 'explore.json').read_text())['rows']; pc = lambda v: 100 * (v['ratio'] - 1); q = R / 'readings.json'
    read = json.loads(q.read_text()); V |= {k: f(100 * read[n]['readings'], 0) for k, n in (('rep_read_lo', 'usgs_ny'), ('rep_read_hi', 'usgs_wa'), ('rep_read_p', 'dwd_p'), ('rep_read_pm', 'aurn_pm25'))}
    # ---------------------------------------------------------------- development of the final version
    K = ('0', '3', '6', '8', '10'); c = lambda n: [f"{f(E[n][k]['ratio'])}$\\,\\pm\\,${f((E[n][k]['hi'] - E[n][k]['lo']) / 2)}" for k in K]
    ROW = [('Networks trained with up to eight lost sensors', [('writer', 'Writer alone'), ('imagined', 'Reader with imagined readings alone'), ('upt', 'UPT, average of the two'), ('untied', 'Writer and free answers, not tied'), ('upt64', 'UPT with $64$ imagined rows')]),
           ('UPT with a critic that weights the imagined rows', [('critic_rank', 'Ranking loss'), ('critic_jepa', 'Regression on hidden features'), ('critic_target', 'Log loss of the target'), ('critic_all', 'All three')]),
           ('Other training of the writer (writer alone)', [('tri_any', 'As in UPT'), ('tri_two', 'Two mosaic states per row'), ('tri_teach', 'With teacher signal'), ('tri_lam3', '$\\lambda_x=0.3$')]),
           ('Matched transformer', [('tri_plain_teach', 'With teacher signal'), ('one_free', 'Trained with at most one lost sensor'), ('none_free', 'Trained without removed sensors')]),
           ('UPT trained with fewer failures', [('one_upt', 'At most one lost sensor'), ('none_upt', 'No removed sensor')])]
    rows = []
    for t, r in ROW:
        rows += ['\\midrule'] * bool(rows) + ['\\multicolumn{6}{@{}l@{}}{\\emph{' + t + '}} \\\\'] + [' & '.join([n, *c(k)]) for k, n in r]
    V['table_explore'] = table('tab:s-explore', 'Development of the final version.', 'lrrrrr', 'Lost sensors & 0 & 3 & 6 & 8 & 10', rows, 'CRPS on development windows relative to one matched transformer that was trained with up to eight lost sensors. The number after $\\pm$ is half the width of the $95\\%$ interval over $92$ groups. All networks have $3{,}000$ training steps and one seed. The first two blocks use $1{,}099$ windows, the third block and the first row of the fourth use $367$, and all other rows use $184$.', 'footnotesize')
    V['critic_best'] = f(max(100 * (1 - E[f'critic_{c}'][k]['ratio'] / E['upt'][k]['ratio']) for c in ('rank', 'jepa', 'target', 'all') for k in K), 1); t = [-pc(E['tri_plain_teach'][k]) for k in K]; V['teach_plain_lo'], V['teach_plain_hi'] = span(t); V['none_free_worst'] = f(max(pc(E['none_free'][k]) for k in K), 0)
    V |= {f'dev2_upt_{k}': f(-pc(E['upt'][k]), 1) for k in K} | {f'dev2_none_{k}': f(-pc(E['none_upt'][k]), 1) for k in K}
    # statements in the text that carry no number of their own
    assert all(E['none_upt'][k]['hi'] < 1 for k in K) and all(E['writer'][k]['hi'] < 1 for k in K) and all(E['writer'][a]['ratio'] > E['writer'][b]['ratio'] for a, b in zip(K, K[1:])), 'the writer alone is better, and the more so the more sensors are lost'
    assert abs(E['imagined']['0']['ratio'] - 1) < .002 and all(E['imagined'][k]['hi'] < 1 for k in K[1:]) and all(E['upt'][k]['ratio'] < min(E['writer'][k]['ratio'], E['imagined'][k]['ratio']) for k in K[:4]) and all(abs(E['upt'][k]['ratio'] - E['untied'][k]['ratio']) < .003 for k in K)
    p = R / 'second' / 'analysis.json'
    if not p.exists():
        return V
    # ---------------------------------------------------------------- the test itself
    A = json.loads(p.read_text()); P, S, T, N = A['primary'], A['secondary'], A['table'], A['networks']; V.update(windows2=big(A['windows']), groups2=str(A['groups']), **{f'win2_{n}': str(v[0]) for n, v in A['per_network'].items()}, **{f'grp2_{n}': str(v[1]) for n, v in A['per_network'].items()}, **{f'rep2_{n}': f(v, 2) for n, v in A.get('repeated', {}).items()})
    for k, v in P.items():
        V.update({f'r2_{k}': f(v['ratio']), f'lo2_{k}': f(v['lo']), f'hi2_{k}': f(v['hi']), f'pct2_{k}': f(abs(pc(v)), 1), f'p2_{k}': pv(v['p']).strip('$'), f'w2_{k}': pv(v['wilcoxon']).strip('$'), f'better2_{k}': str(v['better']), f'of2_{k}': str(v['groups'])})
    for k, v in S.items():
        a, e = k.split('|'); a = a.replace('/', '_vs_'); V.update({f's2_{a}_{e}': f(v['crps']['ratio']), f's2lo_{a}_{e}': f(v['crps']['lo']), f's2hi_{a}_{e}': f(v['crps']['hi']), f's2pct_{a}_{e}': f(abs(pc(v['crps'])), 1), f's2bin_{a}_{e}': f(abs(v['bin']['gain']))})
    for k, v in T.items():
        if v:
            a, e = k.split('|'); V.update({f't2_{a}_{e}': f(100 * v['crps'], 1), f'cov2_{a}_{e}': f(100 * v['cov'], 0)})
    NAME = {'A': 'UPT and two matched transformers, both trained with up to eight lost sensors', 'C': 'UPT that never saw a failure and two matched transformers trained with up to eight lost sensors', 'B': 'UPT and TabPFN-3.5, averages of three networks and every third target'}; rows = []
    for g in 'ACB':
        if f'{g}0' in P:
            rows += ['\\midrule'] * bool(rows) + ['\\multicolumn{6}{@{}l@{}}{\\emph{' + NAME[g] + '}} \\\\'] + [' & '.join([str(k), f(P[f'{g}{k}']['ratio']), f"[{f(P[f'{g}{k}']['lo'])}, {f(P[f'{g}{k}']['hi'])}]", pv(P[f'{g}{k}']['p']), pv(P[f'{g}{k}']['wilcoxon']), f"{P[f'{g}{k}']['better']} of {P[f'{g}{k}']['groups']}"]) for k in LOST if f'{g}{k}' in P]
    V['table_second'] = table('tab:second', '\\textbf{Primary comparisons of the second test.}', 'lrrrrr', ' & & & \\multicolumn{2}{c}{$P$ value} & \\\\\n\\cmidrule(lr){4-5}\nLost sensors & CRPS ratio & $99.55\\%$ interval & $t$ test & Signed rank & Groups better', rows, 'CRPS of UPT divided by that of the other system; values below one mean that UPT is more accurate. The intervals have a joint level of $95\\%$ for all eleven planned comparisons. $P$ values are two-sided and not corrected.', 'footnotesize', 't')
    # what each part contributes: all systems relative to one matched transformer
    SYS = [('free', 'One matched transformer', '0.88', 'yes', 'no'), ('pair', 'Two matched transformers', '1.76', 'yes', 'no'), ('writer', 'Writer alone', '0.92', 'yes', 'yes'), ('imagined', 'Reader with imagined readings', '1.81', 'yes', 'yes'), ('upt', 'UPT', '1.81', 'yes', 'yes'), ('untied', 'Writer and free answers', '1.81', 'yes', 'no'), ('free_never', 'One matched transformer', '0.88', 'no', 'no'), ('upt_never', 'UPT', '1.81', 'no', 'yes')]
    rel = lambda n, k: '1' if n == 'free' else (f"{f(S[f'{n}/free|{k}']['crps']['ratio'])}" if f'{n}/free|{k}' in S else (f(S[f'{n}/free_s1|{k}']['crps']['ratio']) if f'{n}/free_s1|{k}' in S else '--'))
    V['table_parts'] = table('tab:parts', '\\textbf{What each part contributes.}', 'lrccrrrr', ' & Weights & Failures in & Answers & \\multicolumn{4}{c}{CRPS relative to one matched transformer} \\\\\n\\cmidrule(l){5-8}\nSystem & (millions) & training & tied & 0 lost & 3 lost & 6 lost & 9 lost', ['\\midrule'] * 0 + [' & '.join([t, w, y, z, *(rel(n, k) for k in LOST)]) for n, t, w, y, z in SYS], 'Second test, means over the three seeds; the last two rows belong to one seed. The $95\\%$ intervals are given in Supplementary Table~S@@num_parts@@.', 'footnotesize', 't', '\\setlength{\\tabcolsep}{4.4pt}\n')
    return V
