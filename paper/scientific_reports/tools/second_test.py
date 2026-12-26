"""Numbers and tables of the second test for the paper: values(folder, helpers of make_results.py) reads explore.json (explore.py), readings.json,
second/analysis.json (analyze_second.py), second/windows.json (describe_second.py) and theory/imagined.jsonl (imagined.py)."""
import json, math

LOST = (0, 3, 6, 9); K5 = ('0', '3', '6', '8', '10')


def values(R, fmt):
    f, pv, big, table, NET, span = (fmt[k] for k in ('f', 'pv', 'big', 'table', 'NET', 'span')); V = {}; E = json.loads((R / 'explore.json').read_text())['rows']; pc = lambda v: 100 * (v['ratio'] - 1)
    pm = lambda v, d=3: f"{f(v['ratio'], d)}$\\,\\pm\\,${f((v['hi'] - v['lo']) / 2, d)}"; head = lambda n, t: '\\multicolumn{' + str(n) + '}{@{}l@{}}{\\emph{' + t + '}} \\\\'
    read = json.loads((R / 'readings.json').read_text()); V |= {k: f(100 * read[n]['readings'], 0) for k, n in (('rep_read_lo', 'usgs_ny'), ('rep_read_hi', 'usgs_wa'), ('rep_read_p', 'dwd_p'), ('rep_read_pm', 'aurn_pm25'))}
    # ---------------------------------------------------------------- development of the final version
    ROW = [('Trained with up to eight lost sensors', [('writer', 'Writer alone'), ('imagined', 'Imagined readings alone'), ('upt', 'UPT, the average of the two'), ('untied', 'Writer and free answers'), ('upt64', 'UPT with $64$ imagined rows')]),
           ('UPT with a critic that weights the imagined rows', [('critic_rank', 'Ranking loss'), ('critic_jepa', 'Regression on hidden features'), ('critic_target', 'Log loss of the target'), ('critic_all', 'All three')]),
           ('Other training of the writer, writer alone', [('tri_any', 'As in UPT'), ('tri_two', 'Two mosaic states per row'), ('tri_teach', 'With teacher signal'), ('tri_lam3', '$\\lambda_x=0.3$')]),
           ('Matched transformer', [('tri_plain_teach', 'With teacher signal'), ('one_free', 'At most one lost sensor'), ('none_free', 'No removed sensor')]),
           ('UPT, trained with fewer failures', [('one_upt', 'At most one lost sensor'), ('none_upt', 'No removed sensor')])]
    rows = []
    for t, r in ROW:
        rows += ['\\midrule'] * bool(rows) + [head(6, t)] + [' & '.join([n, *(pm(E[k][x]) for x in K5)]) for k, n in r]
    V['table_explore'] = table('tab:s-explore', 'Development of the final version.', 'lrrrrr', 'Lost sensors & 0 & 3 & 6 & 8 & 10', rows, 'CRPS on development windows relative to one matched transformer that was trained with up to eight lost sensors. The number after $\\pm$ is half the width of the $95\\%$ interval over $92$ groups. All networks have $3{,}000$ training steps and one seed. The imagined rows were still drawn independently of each other. The first two blocks use $1{,}099$ windows, the third block and the first row of the fourth use $367$, and all other rows use $184$.', 'footnotesize', sep='\\setlength{\\tabcolsep}{3.9pt}\n')
    V['critic_best'] = f(max(100 * (1 - E[f'critic_{c}'][k]['ratio'] / E['upt'][k]['ratio']) for c in ('rank', 'jepa', 'target', 'all') for k in K5), 1); V['rows_best'] = f(max(100 * (1 - E['upt64'][k]['ratio'] / E['upt'][k]['ratio']) for k in K5), 1); V['teach_plain_lo'], V['teach_plain_hi'] = span([-pc(E['tri_plain_teach'][k]) for k in K5], 1); V['none_free_worst'] = f(max(pc(E['none_free'][k]) for k in K5), 0)
    V |= {f'dev2_upt_{k}': f(-pc(E['upt'][k]), 1) for k in K5} | {f'dev2_none_{k}': f(-pc(E['none_upt'][k]), 1) for k in K5}
    # statements in the text that carry no number of their own
    assert all(E['none_upt'][k]['hi'] < 1 for k in K5) and all(E['writer'][k]['hi'] < 1 for k in K5) and all(E['writer'][a]['ratio'] > E['writer'][b]['ratio'] for a, b in zip(K5, K5[1:])), 'the writer alone is better, and the more so the more sensors are lost'
    assert abs(E['imagined']['0']['ratio'] - 1) < .002 and all(E['imagined'][k]['hi'] < 1 for k in K5[1:]) and all((E['upt'][k]['ratio'] < min(E['writer'][k]['ratio'], E['imagined'][k]['ratio'])) == (k in ('0', '3', '6')) and E['upt'][k]['ratio'] < E['writer'][k]['ratio'] + .01 for k in K5) and all(abs(E['upt'][k]['ratio'] - E['untied'][k]['ratio']) < .003 for k in K5)
    # ---------------------------------------------------------------- Theorem 4 with other writers and other predictors, development windows
    p = R / 'variants.json'
    if p.exists():
        X = json.loads(p.read_text()); X, V['wr_windows'], V['wr_groups'] = X['rows'], big(X['windows']), str(X['groups']); rows = []
        for t, k in (('Density of the writer of UPT', 's1'), ('Density of the writer of UPT-G', 'old'), ('Closed-form Gaussian model of the window', 'normal')):
            rows += ['\\midrule'] * bool(rows) + [head(5, t)] + [' & '.join([n, *(pm(X[f'{q}_{k}'][str(l)]) for l in LOST)]) for q, n in (('writer', 'Density alone'), ('imagined', 'Reader with imagined readings'), ('upt', 'Average of the two'))]
        V['table_writers'] = table('tab:s-writers', 'One reader with three densities.', 'lrrrr', 'Lost sensors & 0 & 3 & 6 & 9', rows, f"CRPS relative to the free answers of the reader; the number after $\\pm$ is half the width of the $95\\%$ interval over {V['wr_groups']} groups of network and period (${V['wr_windows']}$ development windows). All networks were trained for $3{{,}}000$ steps.", 'footnotesize')
        V |= {f'wr_{q}_{k}_{l}': f(X[f'{q}_{k}'][str(l)]['ratio']) for q in ('writer', 'imagined', 'upt') for k in ('s1', 'old', 'none', 'normal') for l in LOST}
        V |= {f'wr_gain_{k}_{l}': f(abs(pc(X[f'imagined_{k}'][str(l)])), 1) for k in ('s1', 'old', 'normal') for l in LOST}
        assert all(X['imagined_s1'][str(l)]['hi'] < 1 and X['imagined_normal'][str(l)]['lo'] > 1 and X['imagined_old'][str(l)]['ratio'] > 1 and X['upt_normal'][str(l)]['lo'] > 1 for l in LOST[1:])
        Y = json.loads(p.read_text()).get('rows64')                                                      # 64 instead of 16 imagined rows, evenly spread over the worlds
        if Y:
            V |= {f'r64_{k}': f(max(-pc(Y[k][str(l)]) for l in LOST), 1) for k in ('upt', 'imagined')}
    p = R / 'variants' / 'fill_in.json'
    if p.exists():
        X = json.loads(p.read_text()); X, G = X['rows'], X['groups']; V['fi_old_lo'], V['fi_old_hi'] = span([X['old'][str(l)]['more'] for l in LOST[1:]], 2); V['fi_normal_lo'], V['fi_normal_hi'] = span([X['normal'][str(l)]['median'] for l in LOST[1:]], 2)
        assert all(X['normal'][str(l)]['worse'] == G and X['old'][str(l)]['more'] > X['old'][str(l)]['half'] and X['normal'][str(l)]['more'] > 10 * X['normal'][str(l)]['median'] for l in LOST[1:]); V['fi_groups'] = str(G)
    # ---------------------------------------------------------------- one matched transformer with twice as many blocks; development windows
    p = R / 'variants.json'; B = json.loads(p.read_text()) if p.exists() else {}
    if 'larger' in B:
        w = json.loads((R / 'weights.json').read_text()); m = lambda *n: f(sum(w[x]['weights'] for x in n) / 1e6, 2); V['big_weights'] = m('b_plain'); row = lambda n, k, X: ' & '.join([n, k, *(pm(X[str(l)]) for l in LOST)])
        rows = [f"Matched, four blocks & {m('a_plain')} & 1 & 1 & 1 & 1", row('Matched, eight blocks', m('b_plain'), B['rows']['free_b1']), row('UPT', m('n_any', 'a_plain'), B['rows']['upt_s1']), '\\midrule', row('UPT / eight blocks', '', B['larger']['upt_s1'])]
        V |= {f'big_{k}_{l}': f(X[str(l)]['ratio']) for k, X in (('free', B['rows']['free_b1']), ('upt', B['larger']['upt_s1'])) for l in LOST} | {f'big_pct_{k}_{l}': f(abs(pc(X[str(l)])), 1) for k, X in (('free', B['rows']['free_b1']), ('upt', B['larger']['upt_s1'])) for l in LOST} | {f'big_better_{l}': str(B['larger']['upt_s1'][str(l)]['better']) for l in LOST}
        V['big_pct_free_lo'], V['big_pct_free_hi'] = span([-pc(B['rows']['free_b1'][str(l)]) for l in LOST], 1); V['big_pct_upt_lo'], V['big_pct_upt_hi'] = span([-pc(B['larger']['upt_s1'][str(l)]) for l in LOST], 1); V['big_pct_dev_0'] = f(-pc(B['rows']['upt_s1']['0']), 1)
        assert all(B['rows']['free_b1'][str(l)]['hi'] < 1 and B['larger']['upt_s1'][str(l)]['hi'] < 1 for l in LOST), 'twice the blocks help a little, and UPT stays more accurate'
        V['table_larger'] = table('tab:s-larger', 'One larger transformer.', 'lrrrrr', 'System & Weights & 0 & 3 & 6 & 9', rows, f"CRPS on ${V['wr_windows']}$ development windows by the number of randomly lost sensors, relative to the matched transformer with four blocks. Weights are in millions. In the last row, the CRPS of UPT is divided by that of the transformer with eight blocks. The number after $\\pm$ is half the width of the $95\\%$ interval over {V.get('wr_groups')} groups. All networks were trained for $3{{,}}000$ steps.", 'footnotesize')
    # ---------------------------------------------------------------- failures in groups, queries after the calibration; development windows
    REST = (('upt_s1', 'UPT'), ('writer_s1', 'Writer alone'), ('imagined_s1', 'Reader, imagined readings'), ('upt_none', 'UPT, no failure seen'), ('free_none', 'Matched, no failure seen'))
    lines = lambda X, names: [' & '.join([n, *(pm(X[k][str(l)]) for l in LOST)]) for k, n in names]
    half = f"The number after $\\pm$ is half the width of the $95\\%$ interval over {V.get('wr_groups')} groups."
    p = R / 'outages.json'
    if p.exists():
        X = {k: v['rows'] for k, v in json.loads(p.read_text()).items()}; rows = []
        for kind, t in (('random', 'As in the tests: lost at random, anew for every query'), ('best', 'The same sensors in the whole window, the most informative ones first'), ('block', 'The same sensors in the whole window, a block of similar ones')):
            rows += ['\\midrule'] * bool(rows) + [head(5, t)] + lines(X[kind], (('free_s1 / no failure', 'Matched / itself, none lost'), *REST))
            V |= {f'og_{k}_{kind}_{l}': f(v[str(l)]['ratio']) for k, v in X[kind].items() if '/' not in k for l in LOST} | {f'og_pct_{k}_{kind}_{l}': f(abs(pc(v[str(l)])), 1) for k, v in X[kind].items() if '/' not in k for l in LOST} | {f'og_hard_{kind}_{l}': f(pc(X[kind]['free_s1 / no failure'][str(l)]), 0) for l in LOST}
        V['op_lead_lo'], V['op_lead_hi'] = span([-pc(X[k]['upt_s1'][str(l)]) for k in ('best', 'block') for l in (6, 9)], 0); hard = lambda k, l: X[k]['free_s1 / no failure'][str(l)]['ratio']
        assert all(X[k]['upt_s1'][str(l)]['ratio'] < X['random']['upt_s1'][str(l)]['ratio'] and X[k]['upt_none'][str(l)]['ratio'] < 1 < X[k]['free_none'][str(l)]['ratio'] and hard(k, l) > hard('random', l) for k in ('best', 'block') for l in LOST[1:]), 'grouped failures cost more, the lead of UPT grows, and UPT that never saw a failure stays ahead'
        V['og_never_worst'] = f(max(pc(X[k]['free_none'][str(l)]) for k in ('best', 'block') for l in LOST), 0)
        V['table_groups'] = table('tab:s-groups', 'Failures in groups.', 'lrrrr', 'Lost sensors & 0 & 3 & 6 & 9', rows, f"CRPS on ${V['wr_windows']}$ development windows. ``Matched'' is the matched transformer trained with up to eight randomly lost sensors. The first row of a block divides its CRPS by its own CRPS without a failure. In the other rows, the CRPS is divided by that of the matched transformer under the same failures. ``No failure seen'': trained without a failure. {half} All networks were trained for $3{{,}}000$ steps.", 'footnotesize')
    p = R / 'later.json'
    if p.exists():
        Z = json.loads(p.read_text()); H = Z['shift']; assert big(Z['windows']) == V['wr_windows'] and str(Z['groups']) == V['wr_groups']; NN = (('usgs_ny', 'New York'), ('usgs_wa', 'Washington'), ('dwd_p', 'Air pressure'), ('aurn_pm25', 'PM$_{2.5}$')); near = [H['later'][n] for n, _ in NN[:3]]
        V['la_shift_lo'], V['la_shift_hi'] = span(near, 1); V['la_shift_pm'] = f(H['later']['aurn_pm25'], 1); V['la_shift_random_lo'], V['la_shift_random_hi'] = span(list(H['random'].values()), 1); U = {'free_s1': Z['later / random, units of the target']['free_s1']}
        rows = [head(5, 'Networks trained with a random division of the instants')] + lines(U, [('free_s1', 'Matched / itself, random division')]) + lines(Z['later'], REST); T = Z.get('trained')
        V |= {f'la_{k}_{l}': f(v[str(l)]['ratio']) for k, v in Z['later'].items() for l in LOST} | {f'la_pct_{k}_{l}': f(abs(pc(v[str(l)])), 1) for k, v in Z['later'].items() for l in LOST} | {f'la_more_{l}': f(U['free_s1'][str(l)]['ratio'], 1) for l in LOST}
        if T:
            rows += ['\\midrule', head(5, 'The same networks after $1{,}000$ further training steps in the order of time')] + lines(Z['trained / later'], [('free_l1', 'Matched / itself before'), ('upt_l1', 'UPT / itself before')]) + lines(T, [(k.replace('_s1', '_l1'), n) for k, n in REST[:3]])
            V |= {f'lt_{k}_{l}': f(v[str(l)]['ratio']) for k, v in T.items() for l in LOST} | {f'lt_pct_{k}_{l}': f(abs(pc(v[str(l)])), 1) for k, v in T.items() for l in LOST} | {f'lt_less_{k}_{l}': f(-pc(v[str(l)]), 0) for k, v in Z['trained / later'].items() for l in LOST}
            assert T['upt_l1']['0']['hi'] < 1 and all(T['upt_l1'][str(l)]['lo'] < 1 < T['upt_l1'][str(l)]['hi'] for l in LOST[1:]) and min(Z['networks']['usgs_wa']['trained']['upt_l1']['ratio']) > 1 and all(T['imagined_l1'][str(l)]['lo'] > 1 for l in LOST[1:]) and all(Z['later / random, units of the target'][k][str(l)]['ratio'] > 2 for k in ('free_s1', 'upt_s1') for l in LOST), 'after the further training UPT leads with all sensors only, and not in Washington'
            for k in ('free', 'upt'):
                V[f'lt_less_{k}_lo'], V[f'lt_less_{k}_hi'] = span([-pc(Z['trained / later'][f'{k}_l1'][str(l)]) for l in LOST], 0)
        assert all(abs(Z['networks'][n]['later']['upt_s1']['ratio'][j] - 1) < .02 for n, _ in NN if n != 'dwd_p' for j in range(4)) and all(Z['networks'][n]['later']['upt_s1']['ratio'][3] > 1 for n, _ in NN if n != 'dwd_p'), 'with later queries the lead comes from air pressure'
        N = Z['networks']; use = [('later', 's1', 'before')] + [('trained', 'l1', 'after')] * bool(T); rows += ['\\midrule', head(5, 'UPT divided by the matched transformer in each network' + (', before and after the further training' if T else ''))]
        rows += [' & '.join([n + (f', {w}' if T else ''), *(f(x) for x in N[k][d][f'upt_{t}']['ratio'])]) for k, n in NN for d, t, w in use]; rows += ['\\midrule', head(5, 'Targets inside the central $90\\%$ interval, in percent, mean of the two river networks')]
        cov = lambda s, d, nets: [100 * sum(N[k][d][s]['cov'][j] for k in nets) / len(nets) for j in range(4)]; riv = [k for k, _ in NN[:2]]
        for d, t, w in [('random', 's1', 'random division')] + [('later', 's1', 'later queries')] + [('trained', 'l1', 'later, trained further')] * bool(T):
            for m, n in (('free', 'Matched'), ('upt', 'UPT')):
                rows.append(' & '.join([f'{n}, {w}', *(f(x, 0) for x in cov(f'{m}_{t}', d, riv))])); V |= {f'la_cov_{m}_{d}_{l}': f(x, 0) for l, x in zip(LOST, cov(f'{m}_{t}', d, riv))} | {f'la_cov_{m}_{d}_{k}_{l}': f(x, 0) for k, _ in NN for l, x in zip(LOST, cov(f'{m}_{t}', d, [k]))}
            V[f'la_cov_{d}_lo'], V[f'la_cov_{d}_hi'] = span([x for k in riv for m in ('free', 'upt') for x in cov(f'{m}_{t}', d, [k])], 0)
        V |= {f'la_net_{d}_{k}_{l}': f(N[k][d][f'upt_{t}']['ratio'][j]) for k, _ in NN for d, t, _ in use for j, l in enumerate(LOST)}
        V['table_later'] = table('tab:s-later', 'Queries after the calibration.', 'lrrrr', 'Lost sensors & 0 & 3 & 6 & 9', rows, f"The same instants of ${V['wr_windows']}$ development windows as in Supplementary Table~\\ref{{tab:s-groups}}, in the order of time: the first $48$ are the calibration rows, the last $48$ the queries. Where nothing else is stated, the CRPS is divided by that of the matched transformer after the same training on the same queries. The first row compares the matched transformer with itself on the same instants divided at random, in the units of the target. {half}", 'footnotesize')
    p = R / 'readers.json'
    if p.exists():
        X = json.loads(p.read_text()); T0, X = X['sets'], X['rows']; rows = []; KIND = (('linear', 'Bayesian linear regression'), ('forest', 'Random forest'), ('process', 'Gaussian process'), ('tabicl', 'TabICLv2, a foundation model')); V |= {'rd_windows': big(T0['simple']['windows']), 'rd_groups': str(T0['simple']['groups']), 'ti_windows': big(T0['tabicl']['windows']), 'ti_groups': str(T0['tabicl']['groups'])}
        for k, t in KIND:
            rows += ['\\midrule'] * bool(rows) + [head(5, t)] + [' & '.join([n, *(pm(X[f'{k} imagined/{w}'][str(l)]) for l in LOST)]) for w, n in (('mean', 'Mean value'), ('ridge', 'Ridge regression'), ('refit', 'Nothing: new fit for every query'))]
        V['table_readers'] = table('tab:s-readers', 'Imagined readings for other predictors.', 'lrrrr', 'Lost readings replaced by & 0 & 3 & 6 & 9', rows, f"CRPS with imagined readings divided by the CRPS with another way of handling lost readings; values below one favour imagined readings. The number after $\\pm$ is half the width of the $95\\%$ interval over the groups of network and period: ${V['rd_windows']}$ development windows in {V['rd_groups']} groups for the first three predictors, ${V['ti_windows']}$ windows in {V['ti_groups']} groups for TabICLv2.", 'footnotesize')
        for w in ('mean', 'ridge', 'refit'):
            for l in LOST:
                v = [-pc(X[f'{k} imagined/{w}'][str(l)]) for k, _ in KIND]; V[f'rd_{w}_lo_{l}'], V[f'rd_{w}_hi_{l}'] = span(v, 0); V |= {f'rd_{w}_{k}_{l}': f(t, 0) for (k, _), t in zip(KIND, v)}
        V |= {f'ti_{way}_{o}_{l}': f(X[f'tabicl {way}/{o}'][str(l)]['ratio']) for way in ('imagined', 'refit') for o in ('upt', 'free') for l in LOST} | {f'ti_gain_{way}_{l}': f(100 * (1 - 1 / X[f'tabicl {way}/upt'][str(l)]['ratio']), 0) for way in ('imagined', 'refit') for l in LOST}
        # statements in the text that carry no number of their own
        assert all(X[f'{k} imagined/{w}'][str(l)]['hi'] < 1 for k, _ in KIND for w in ('mean', 'ridge') for l in LOST[1:]) and all(X[f'{k} imagined/refit'][str(l)]['ratio'] < 1 for k, _ in KIND for l in LOST[1:]) and all(X[f'{k} imagined/refit'][str(l)]['hi'] < 1 for k, _ in KIND[:3] for l in LOST[1:]) and all(X[f'tabicl {w}/upt'][str(l)]['lo'] > 1 for w in ('imagined', 'refit') for l in LOST)
    # ---------------------------------------------------------------- Theorem 4 on the known law
    p = R / 'theory' / 'imagined.jsonl'
    if p.exists():
        D = [json.loads(l) for l in open(p)]; V.update(imagined_values(D, f, table))
    p = R / 'second' / 'analysis.json'
    if not p.exists():
        return V
    # ---------------------------------------------------------------- the test itself
    A = json.loads(p.read_text()); W = json.loads((R / 'second' / 'windows.json').read_text()); P, S, T, N, B = (A[k] for k in ('primary', 'secondary', 'table', 'networks', 'blocks'))
    X = json.loads((R / 'second' / 'exact.json').read_text()); V['ex_max'] = f(max(abs(pc(X['rows'][s][str(l)])) for s in ('upt_s1', 'upt_never') for l in LOST), 2); V['ex_windows'] = big(X['windows']); X = json.loads((R / 'second' / 'exact_all.json').read_text())['rows']; V['ex_all_max'] = f(max(abs(pc(v)) for s in X.values() for v in s.values()), 1)
    V.update(windows2=big(A['windows']), groups2=str(A['groups']), planned2=big(sum(W[n]['planned'] for n, _ in NET)))
    for n, _ in NET:
        assert W[n]['windows'] == A['per_network'][n][0] and W[n]['groups'] == A['per_network'][n][1]; V |= {f'win2_{n}': big(W[n]['windows']), f'grp2_{n}': str(W[n]['groups']), f'rep2_{n}': f(W[n]['repeated_targets'], 2)}
    for k, v in P.items():
        V.update({f'r2_{k}': f(v['ratio']), f'lo2_{k}': f(v['lo']), f'hi2_{k}': f(v['hi']), f'pct2_{k}': f(abs(pc(v)), 1), f'p2_{k}': pv(v['p']).strip('$'), f'w2_{k}': pv(v['wilcoxon']).strip('$'), f'better2_{k}': str(v['better']), f'of2_{k}': str(v['groups'])})
    for k, v in S.items():
        a, e = k.split('|'); a = a.replace('/', '_vs_'); V.update({f's2_{a}_{e}': f(v['crps']['ratio']), f's2lo_{a}_{e}': f(v['crps']['lo']), f's2hi_{a}_{e}': f(v['crps']['hi']), f's2pct_{a}_{e}': f(abs(pc(v['crps'])), 1), f's2bin_{a}_{e}': f(abs(v['bin']['gain']))})
    # numbers of the running text
    r = lambda k, l: S[f'{k}|{l}']['crps']['ratio']; low = lambda v: 100 * (1 - v); net9 = {n: low(N['A9'][n]['ratio']) for n, _ in NET}; best = max(net9, key=net9.get); assert best == 'dwd_p_f' and all(N['A9'][n]['hi'] < 1 for n, _ in NET)
    V['worst2_A0'] = f(100 * (P['A0']['hi'] - 1), 1); V['net2_A9_max'] = f(net9[best], 1); V['net2_A9_lo'], V['net2_A9_hi'] = span([v for n, v in net9.items() if n != best], 1); V['net2_C6_lo'], V['net2_C6_hi'] = span([-low(N['C6'][n]['ratio']) for n, _ in NET if n.startswith('usgs')], 1); V['net2_C6_rest'] = f(max(-low(N['C6'][n]['ratio']) for n, _ in NET if not n.startswith('usgs')), 1)
    V['never2_p_lo'], V['never2_p_hi'] = span([low(N[f'C{l}']['dwd_p_f']['ratio']) for l in LOST], 1); V['first2_lo'], V['first2_hi'] = span([-low(r('writer_first/free_all', l)) for l in (0, 3, 6)], 1); V['gain2_lo'], V['gain2_hi'] = span([low(r('upt_all/writer_first', l)) for l in LOST], 1); V['seen2_lo'], V['seen2_hi'] = span([-low(r('upt_never/upt_s1', l)) for l in LOST], 1)
    q = [-low(N[f'C{l}'][n]['ratio']) for n, _ in NET if n.startswith('usgs') for l in LOST]; V['never2_r_lo'], V['never2_r_hi'] = span(q, 1); assert min(q) > 0; V['never2_o_max'] = f(max(abs(low(N[f'C{l}'][n]['ratio'])) for n, _ in NET if not n.startswith('usgs') and n != 'dwd_p_f' for l in LOST), 1)
    V['bl2_A6_hi'] = f(B['A6']['4']['hi'], 4); assert all((B[k][b]['hi'] < 1) == (P[k]['hi'] < 1) for k in ('A0', 'A3', 'A6', 'A9') for b in ('2', '4')) and P['C6']['lo'] > 1 and all(B[k][b]['lo'] < 1 < B[k][b]['hi'] for k in ('C0', 'C3', 'C6', 'C9') for b in ('2', '4'))
    assert all(N[f'A{l}'][n]['ratio'] < 1 for l in LOST for n in ('dwd_p_f', 'dwd_t2m_f')) and all(N[f'A{l}'][n]['lo'] < 1 < N[f'A{l}'][n]['hi'] for l in (0, 3) for n, _ in NET if n.startswith('usgs'))
    V['share2_rivers'] = f(100 * sum(W[n]['windows'] for n, _ in NET if n.startswith('usgs')) / A['windows'], 0)
    V['pair2_lo'], V['pair2_hi'] = span([low(r('pair/free', l)) for l in LOST], 1)
    V |= {f'tie2_{l}': f(low(1 / r('upt/untied', l)), 1) for l in (3, 6)}; one0 = [r('upt/free', 0), r('pair/free', 0)]; assert abs(one0[0] - one0[1]) < .002
    assert P['A3']['p'] > .05 / 11 > P['A6']['p'] and all(P[f'C{l}']['p'] > .05 / 11 for l in (0, 3, 9)) and P['C6']['p'] < .05 / 11 and abs(pc(P['C3'])) >= max(abs(pc(P['C0'])), abs(pc(P['C9']))) and all(P[f'A{l}']['hi'] < 1.01 for l in LOST)
    assert all(r('upt/writer', l) < 1.0005 and r('upt/imagined', l) < 1 for l in LOST) and all(S[f'upt/{q}|{l}']['crps']['hi'] < 1 for q in ('writer', 'imagined') for l in (0, 3, 6)) and abs(r('writer_all/writer_first', 0) - 1) < .002 and abs(r('upt/untied', 0) - 1) < .001 and r('upt/untied', 9) < 1
    g = lambda s, l, q: T[f'{s}|{l}'][q]; tied = ('upt', 'pair', 'free', 'writer', 'imagined', 'untied'); V['cov2_lo'], V['cov2_hi'] = span([100 * g(s, l, 'cov') for s in tied for l in LOST], 0); V['cov2_never'] = f(100 * g('free_never', 9, 'cov'), 0); V['cov2_upt_never'] = f(100 * g('upt_never', 9, 'cov'), 0); V['bin2_never'] = f(g('free_never', 9, 'bin'), 2); V['bin2_upt_never'] = f(g('upt_never', 9, 'bin'), 2); V['bin2_pair_small'] = f(max(abs(S[f'upt/pair|{l}']['bin']['gain']) for l in (0, 3)))
    b = S['upt_never/free_never|9']['crps']; V['never2_groups9'] = f"in all ${b['groups']}$ groups" if b['better'] == b['groups'] else f"in ${b['better']}$ of ${b['groups']}$ groups"
    C = json.loads((R / 'second' / 'check.json').read_text()); V['ck_constant'] = str(C['constant']); V['ck_constant_change'] = f"{max(abs(C[k]['without_constant'] - v['ratio']) for k, v in P.items()):.4f}"
    V |= {f'ck_loo_{k}_{e}': f(C[k]['leave_one_out'][i]) for k in P for i, e in enumerate(('lo', 'hi'))} | {f'ck_win_{k}': f(C[k]['windows_equal']) for k in P} | {f'ck_net_{k}': f(C[k]['networks_equal']) for k in P} | {f'ck_perm_{k}': pv(C[k]['permutation']).strip('$') for k in P}
    M = json.loads((R / 'second' / 'timing_cuda.json').read_text()); ms = lambda v: f(1000 * v, 0); V |= {'t2_closed': ms(M['closed_form']), 't2_write': ms(M['write']), 't2_writer': ms(M['writer_queries48']), 't2_patterns': ms(M['writer_patterns2048']), 't2_reader': ms(M['reader_queries48']), 't2_upt': ms(M['upt']), 't2_pair': ms(M['pair_queries48']), 't2_one': ms(M['one_queries48'])}
    # TabICLv2, added after the scoring
    X = json.loads((R / 'second' / 'tabicl.json').read_text()); X2 = X['rows']; V |= {'tc_windows': big(X['windows']), 'tc_groups': str(X['groups'])} | {f'tc_{t}_{l}': f(abs(pc(X2[k][str(l)])), 0) for t, k in (('upt', 'upt_all/tabicl'), ('free', 'free_all/tabicl'), ('imagined', 'imagined_tabicl/tabicl'), ('tied', 'tied_tabicl/tabicl'), ('swap', 'tied_tabicl/upt_all')) for l in LOST}
    assert all(X2[k][str(l)]['hi'] < 1 for k in ('upt_all/tabicl', 'free_all/tabicl', 'writer_first/tabicl', 'tied_tabicl/tabicl') for l in LOST) and all(X2['imagined_tabicl/tabicl'][str(l)]['hi'] < 1 for l in LOST[1:]) and all(X2['tied_tabicl/upt_all'][str(l)]['lo'] > 1 for l in LOST) and all(v < 1 for n in X['networks'].values() for v in n.values())
    V['table_tabicl2'] = table('tab:s-tabicl', 'TabICLv2 on the second test.', 'lrrrr', 'Lost sensors & 0 & 3 & 6 & 9', [' & '.join([t, *(pm(X2[k][str(l)]) for l in LOST)]) for t, k in (('UPT / TabICLv2', 'upt_all/tabicl'), ('Matched transformer / TabICLv2', 'free_all/tabicl'), ('UPT-G / TabICLv2', 'writer_first/tabicl'), ('TabICLv2 with imagined readings / TabICLv2', 'imagined_tabicl/tabicl'), ('UPT with TabICLv2 as reader / TabICLv2', 'tied_tabicl/tabicl'), ('UPT with TabICLv2 as reader / UPT', 'tied_tabicl/upt_all'))], f"Ratio of the CRPS of two systems on every third target (${big(X['windows'])}$ windows, ${X['groups']}$ groups); the number after $\\pm$ is half the width of the $95\\%$ interval. UPT, UPT-G and the matched transformer are averages of three networks. TabICLv2 was added after the scoring of the other systems.", 'footnotesize', sep='\\setlength{\\tabcolsep}{3.1pt}\n')
    NAME = {'A': 'UPT and two matched transformers, all trained with up to eight lost sensors', 'C': 'UPT that never saw a failure, and two matched transformers trained with up to eight lost sensors', 'B': 'UPT and TabPFN-3.5 (averages of three networks, every third target)'}; G = [g for g in 'ACB' if f'{g}0' in P]; rows = []
    for g in G:
        rows += ['\\midrule'] * bool(rows) + [head(6, NAME[g])] + [' & '.join([str(k), f(v['ratio']), f"[{f(v['lo'])}, {f(v['hi'])}]", pv(v['p']), pv(v['wilcoxon']), f"{v['better']} of {v['groups']}"]) for k in LOST if (v := P.get(f'{g}{k}'))]
    V['table_second'] = table('tab:s-second', 'Primary comparisons of the second test.', 'lrrrrr', ' & & & \\multicolumn{2}{c}{$P$ value} & UPT better \\\\\n\\cmidrule(lr){4-5}\nLost sensors & CRPS ratio & $99.55\\%$ interval & $t$ test & Signed rank & in groups', rows, 'CRPS of UPT divided by the CRPS of the other system. Values below one mean that UPT is more accurate. The intervals have a joint level of $95\\%$ for the eleven planned comparisons. $P$ values are two-sided and not corrected.', 'footnotesize')
    # what each part contributes: all systems relative to one matched transformer
    one = lambda n: S.get(f'{n[0]}/{n[1]}|0') and [S[f'{n[0]}/{n[1]}|{k}']['crps'] for k in LOST]
    SYS = [('One matched transformer', '0.88', 'yes', 'no', None), ('Two matched transformers', '1.76', 'yes', 'no', ('pair', 'free')), ('Writer alone', '0.92', 'yes', 'yes', ('writer', 'free')), ('Reader with imagined readings', '1.81', 'yes', 'yes', ('imagined', 'free')), ('UPT (writer and reader)', '1.81', 'yes', 'yes', ('upt', 'free')), ('Writer and free answers', '1.81', 'yes', 'no', ('untied', 'free')),
           ('One matched transformer', '0.88', 'no', 'no', ('free_never', 'free_s1')), ('UPT (writer and reader)', '1.81', 'no', 'yes', ('upt_never', 'free_s1'))]
    V['table_parts'] = table('tab:s-parts', 'What each part of UPT contributes.', 'lrccrrrr', ' & Weights & Failures in & Answers & \\multicolumn{4}{c}{CRPS by number of lost sensors} \\\\\n\\cmidrule(l){5-8}\nSystem & (millions) & training & tied & 0 & 3 & 6 & 9', [' & '.join([t, w, y, z, *((f(v['ratio']) for v in one(n)) if n else ['1'] * 4)]) for t, w, y, z, n in SYS], 'Second test. CRPS relative to one matched transformer that was trained with up to eight lost sensors, for the mean score of three seeds; the last two rows belong to one seed. Supplementary Table~\\ref{tab:s-pairs} gives the intervals.', 'footnotesize', 'ht', '\\setlength{\\tabcolsep}{4.6pt}\n')
    PAIR = [('Trained with up to eight lost sensors, mean of three seeds', [('upt', 'pair'), ('upt', 'free'), ('pair', 'free'), ('writer', 'free'), ('imagined', 'free'), ('untied', 'free'), ('upt', 'untied')]), ('Trained without removed sensors, one seed', [('upt_never', 'pair_s1'), ('upt_never', 'free_s1'), ('upt_never', 'upt_s1'), ('upt_never', 'free_never'), ('writer_never', 'free_s1'), ('imagined_never', 'free_s1'), ('free_never', 'free_s1')]),
            ('Averages of three networks, every third target', [('upt_all', 'free_all'), ('writer_all', 'free_all'), ('writer_first', 'free_all'), ('upt_all', 'writer_first'), ('upt_all', 'writer_gauss'), ('upt_all', 'tabpfn'), ('free_all', 'tabpfn'), ('writer_first', 'tabpfn'), ('tied_tabpfn', 'tabpfn')])]
    SAY = {'upt': 'UPT', 'pair': 'two matched', 'free': 'one matched', 'writer': 'writer', 'imagined': 'imagined readings', 'untied': 'writer and free answers', 'upt_never': 'UPT', 'pair_s1': 'two matched*', 'free_s1': 'one matched*', 'upt_s1': 'UPT*', 'free_never': 'one matched', 'writer_never': 'writer', 'imagined_never': 'imagined readings', 'upt_all': 'UPT', 'free_all': 'matched', 'writer_all': 'writer', 'writer_first': 'UPT-G', 'writer_gauss': 'Gaussian model', 'tabpfn': 'TabPFN-3.5', 'tied_tabpfn': 'UPT with TabPFN-3.5 as reader'}; rows = []
    for t, r in PAIR:
        rows += ['\\midrule'] * bool(rows) + [head(5, t)] + [' & '.join([f'{SAY[a]} / {SAY[b]}', *(pm(S[f'{a}/{b}|{k}']['crps']) if f'{a}/{b}|{k}' in S else '--' for k in LOST)]) for a, b in r if f'{a}/{b}|0' in S]
    V['table_pairs'] = table('tab:s-pairs', 'Second test: further comparisons.', 'lrrrr', 'Lost sensors & 0 & 3 & 6 & 9', rows, 'Ratio of the CRPS of two systems; the number after $\\pm$ is half the width of the $95\\%$ interval. An asterisk marks networks that were trained with up to eight lost sensors.', 'footnotesize')
    LIST = [('Mean of three seeds, all windows', [('upt', 'UPT'), ('pair', 'Two matched transformers'), ('free', 'One matched transformer'), ('writer', 'Writer alone'), ('imagined', 'Reader with imagined readings'), ('untied', 'Writer and free answers')]), ('Trained without removed sensors, one seed, all windows', [('upt_never', 'UPT'), ('free_never', 'One matched transformer'), ('writer_never', 'Writer alone')]), ('Averages of three networks, every third target', [('upt_all', 'UPT'), ('free_all', 'Matched transformer'), ('writer_all', 'Writer alone'), ('writer_first', 'UPT-G'), ('writer_gauss', 'Gaussian model'), ('tabpfn', 'TabPFN-3.5')])]; rows = []
    g = lambda s, k, q, d, m=1.: f(m * T[f'{s}|{k}'][q], d) if T.get(f'{s}|{k}') else '--'
    for t, r in LIST:
        rows += ['\\midrule'] * bool(rows) + [head(11, t)] + [' & '.join([n, *(g(s, k, 'crps', 1, 100.) for k in LOST), *(g(s, k, 'bin', 2) for k in LOST), *(g(s, k, 'cov', 0, 100.) for k in (0, 9))]) for s, n in r if f'{s}|0' in T]
    V['table_scores2'] = table('tab:s-scores2', 'Second test: scores of all systems.', 'lrrrrrrrrrr', ' & \\multicolumn{4}{c}{CRPS} & \\multicolumn{4}{c}{Log loss} & \\multicolumn{2}{c}{Coverage} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-11}\nLost sensors & 0 & 3 & 6 & 9 & 0 & 3 & 6 & 9 & 0 & 9', rows, 'Means over the groups. CRPS in percent of the standard deviation of the calibration targets, log loss at the reporting step in nats, coverage of the central $90\\%$ interval in percent.', 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
    rows = []
    for x in G:
        rows += ['\\midrule'] * bool(rows) + [head(5, NAME[x])] + [' & '.join([t, *(pm(N[f'{x}{k}'][n]) if f'{x}{k}' in N else '--' for k in LOST)]) for n, t in NET]
    V['table_nets2'] = table('tab:s-nets2', 'Second test: primary comparisons on every network.', 'lrrrr', 'Lost sensors & 0 & 3 & 6 & 9', rows, 'Ratio of the CRPS of UPT to that of the other system; the number after $\\pm$ is half the width of the $95\\%$ interval over the $24$ or $10$ groups of the network.', 'footnotesize')
    V['table_blocks2'] = table('tab:s-blocks2', 'Second test: dependence between neighbouring periods.', 'lrrr', 'Comparison and lost sensors & One period & Two periods & Four periods', [' & '.join([f"{ {'A': 'UPT / two matched', 'C': 'UPT never / two matched', 'B': 'UPT / TabPFN-3.5'}[k[0]]}, {k[1:]}", *(f"{f(v['ratio'])} [{f(v['lo'])}, {f(v['hi'])}]" for v in (P[k], B[k]['2'], B[k]['4']))]) for k in P], 'Primary comparisons with $99.55\\%$ intervals when one, two or four neighbouring periods of a network are counted as one group.', 'footnotesize')
    return V


def imagined_values(D, f, table):
    """Theorem 4 on the known law: excess losses of the reader with imagined readings on all 256 patterns against the bound."""
    V = {}; F = D; m = lambda d, a: max(e for e, k in zip(d['excess'], d['alive']) if k == a)
    over = [(e - b) / s for d in F for e, b, s in zip(d['excess'], d['bound'], d['gap_se']) if e > b]; V['im_over'], V['im_over_se'] = str(len(over)), f'{max(over):.1f}'; V['im_norm_lo'], V['im_norm_hi'] = (f'{q(x for d in F for x in d["norm"]):.3f}' for q in (min, max)); V['im_more'] = f'{100 * max(d["again"][0] for d in F):.0f}'
    V['im_full_lo'], V['im_full_hi'] = (f'{q(d["full"] for d in F):.3f}' for q in (min, max)); V['im_none'] = f'{max(abs(m(d, 0)) for d in F):.4f}'; assert len(over) < 5 and max(over) < 1
    V['im_max'] = f'{max(max(d["excess"]) for d in F):.3f}'; V['im_full'] = f'{max(d["full"] for d in F):.3f}'; V['im_readings'] = f'{max(d["readings"] for d in F):.4f}'; V['im_J'] = f'{max(d["J"] for d in F):.3f}'; V['im_gap'] = f'{max(max(e - b for e, b in zip(d["excess"], d["bound"])) for d in F):.4f}'
    return V
