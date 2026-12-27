"""Atlas: many sensor networks for training only, none of them among the networks of any test (PROTOCOL.md).

    python fetch_atlas.py --out ../../data_atlas --source iem|usgs|airnow|noaa|smhi|gb

Every file <name>.npz holds V (instants, stations), ts, ids: one quantity in one region over three weeks before September 2026. The networks of the third test (river flow in Canada,
levels in England and Germany, sea level, wind farms, humidity in Austria, road traffic in New York, particles in India, ozone in North America, wind in Sweden, dew point in the Midwest and
waves) are left out, so that they can be used to see how well UPT does on networks of kinds that it was not trained on.
"""
import argparse, io, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from fetch_third import get, many, number, on_grid, tide_stations

PERIODS = [('2026-01-12', '2026-02-02'), ('2026-04-06', '2026-04-27'), ('2026-06-15', '2026-07-06'), ('2026-08-03', '2026-08-24')]
IEM = {'us_west': 'CA NV', 'us_northwest': 'OR WA ID', 'us_rockies': 'CO UT WY MT NM', 'us_south': 'TX OK', 'us_gulf': 'LA MS AL AR TN', 'us_southeast': 'FL GA SC NC', 'us_northeast': 'NY PA NJ CT MA', 'us_plains': 'NE KS SD ND',
       'alaska': 'AK', 'germany': 'DE_', 'france': 'FR_', 'britain': 'GB_', 'spain': 'ES_ PT_', 'italy': 'IT_ GR_', 'japan': 'JP_ KR_', 'australia': 'AU_ NZ_', 'brazil': 'BR_ AR_', 'nordic': 'NO_ FI_ DK_', 'poland': 'PL_ CZ_ HU_ RO_', 'canada': 'CA_ON CA_AB CA_BC CA_QC', 'turkey': 'TR_', 'southafrica': 'ZA_', 'mexico': 'MX_'}
VARS = dict(tmpf='raw', dwpf='raw', sknt='raw', alti='raw', relh='raw', vsby='raw')
USGS = [('00065', 'raw', 'CO GA OR TX MN VA'), ('00060', 'log1p', 'PA NC CA IN'), ('00010', 'raw', 'OR VA GA PA ID'), ('00095', 'log1p', 'FL TX SC VA'), ('00300', 'raw', 'VA OR GA MD'), ('00400', 'raw', 'VA OR GA MD'), ('63680', 'log1p', 'VA GA KS OR'), ('72019', 'raw', 'FL PA GA TX')]


def store(out, name, ts, R, transform, source):
    ids = sorted(R); V = np.stack([on_grid(ts, *R[i]) for i in ids], 1) if ids else np.zeros((len(ts), 0)); V = np.log1p(np.where(V >= 0, V, np.nan)) if transform == 'log1p' else V; ok = np.isfinite(V)
    use = [j for j in range(V.shape[1]) if ok[:, j].mean() >= .5 and len(np.unique(V[ok[:, j], j])) >= 8][:400]
    if len(use) < 14:
        print(name, 'too few stations', len(use), flush=True); return
    np.savez_compressed(out / f'{name}.npz', V=V[:, use].astype('float32'), ts=ts, ids=np.array(ids)[use], transform=transform, source=source); print(name, len(ts), 'instants', len(use), 'stations', f'{ok[:, use].mean():.2f}', flush=True)


def grid(lo, hi, f):
    return pd.date_range(lo, hi, freq=f, inclusive='left').values.astype('datetime64[s]')


def frames(d, t, i, v):
    return {k: (g[t].values, number(g[v])) for k, g in d.groupby(i) if g[v].notna().sum() > 100}


def iem(out):
    for j, (name, nets) in enumerate(IEM.items()):
        for p in (j % 4, (j + 2) % 4):
            lo, hi = map(pd.Timestamp, PERIODS[p])
            if (out / f'iem_{name}_{p}_tmpf.npz').exists():
                continue
            q = '&'.join(f'network={n}_ASOS' for n in nets.split()) + ''.join(f'&data={v}' for v in VARS) + f'&year1={lo.year}&month1={lo.month}&day1={lo.day}&year2={hi.year}&month2={hi.month}&day2={hi.day}&tz=Etc/UTC&format=onlycomma&latlon=no&missing=empty&trace=empty&report_type=3'
            try:
                d = pd.read_csv(io.BytesIO(get('https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?' + q, tries=3, timeout=400)), dtype=str); d['valid'] = pd.to_datetime(d['valid'])
            except Exception as e:
                print(name, p, 'failed', str(e)[:80], flush=True); continue
            for v, f in VARS.items():
                store(out, f'iem_{name}_{p}_{v}', grid(lo, hi, 'h'), frames(d, 'valid', 'station', v), f, 'Iowa Environmental Mesonet')
            time.sleep(3)


def usgs(out):
    def ask(a):
        (code, f, st), s, p = a; name = f'usgs_{code}_{s}_{p}'; lo, hi = PERIODS[p]
        if (out / f'{name}.npz').exists():
            return
        try:
            b = get(f'https://waterservices.usgs.gov/nwis/iv/?format=rdb&stateCd={s.lower()}&parameterCd={code}&startDT={lo}T00:00Z&endDT={hi}T00:00Z&siteStatus=all', tries=3, missing=True, timeout=600)
        except Exception as e:
            print(name, 'failed', str(e)[:80], flush=True); return
        R, col = {}, None
        for x in b.decode('latin-1').splitlines():                             # one table per site; the first column of the quantity is used
            if x.startswith('#') or x.startswith('5s'):
                continue
            c = x.split('\t')
            if c[0] == 'agency_cd':
                col = next((i for i, h in enumerate(c) if h.endswith('_' + code)), None); continue
            if col is not None and len(c) > col and c[col]:
                R.setdefault(c[1], []).append((c[2] + ' ' + c[3], c[col]))
        T = {}; Z = dict(EST=5, EDT=4, CST=6, CDT=5, MST=7, MDT=6, PST=8, PDT=7, UTC=0, GMT=0)
        for k, r in R.items():
            t = np.array([x[:16].replace(' ', 'T') for x, _ in r], 'datetime64[s]') + np.array([Z.get(x.split()[-1], 0) for x, _ in r], 'timedelta64[h]'); T[k] = t, number([v for _, v in r])
        store(out, name, grid(lo, hi, '30min'), T, f, 'US Geological Survey')
    many(ask, [(u, s, (i + j) % 4) for i, u in enumerate(USGS) for j, s in enumerate(u[2].split())], 3)


def airnow(out):
    for p in (0, 2):
        lo, hi = PERIODS[p]; keep = {'PM2.5': 'log1p', 'PM10': 'log1p', 'NO2': 'log1p', 'CO': 'log1p', 'SO2': 'log1p', 'TEMP': 'raw', 'BARPR': 'raw', 'WS': 'raw', 'RHUM': 'raw'}

        def ask(h):
            b = get(f'https://files.airnowtech.org/airnow/{h:%Y}/{h:%Y%m%d}/HourlyData_{h:%Y%m%d%H}.dat', missing=True).decode('latin-1'); return [(f[2], h.to_datetime64(), f[5], f[7]) for f in (x.split('|') for x in b.splitlines()) if len(f) > 7 and f[5] in keep and f[7]]
        d = pd.DataFrame([r for x in many(ask, pd.date_range(lo, hi, freq='h', inclusive='left'), 12) for r in x], columns=['id', 't', 'q', 'v'])
        for q, f in keep.items():
            store(out, f'airnow_{q.replace(".", "")}_{p}', grid(lo, hi, 'h'), frames(d[d.q == q], 't', 'id', 'v'), f, 'AirNow, preliminary data')


def noaa(out):
    ids = sorted(tide_stations())
    for j, prod in enumerate(('water_temperature', 'air_pressure', 'air_temperature', 'wind')):
        lo, hi = PERIODS[j]; last = str(np.datetime64(hi) - np.timedelta64(1, 'D'))

        def ask(i):
            try:
                b = get(f'https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product={prod}&begin_date={lo.replace("-", "")}&end_date={last.replace("-", "")}&station={i}&time_zone=gmt&units=metric&format=csv', missing=True, tries=3)
            except Exception:
                return i, ([], [])
            d = [x.split(',') for x in b.decode().splitlines() if re.match(r'\d{4}-', x)]; return i, (np.array([x[0].replace(' ', 'T') for x in d], 'datetime64[s]') if d else [], number([x[1] for x in d]))
        store(out, f'noaa_{prod}', grid(lo, hi, '30min'), {k: v for k, v in many(ask, ids, 6) if len(v[0]) > 100}, 'raw', 'NOAA Tides and Currents')


def smhi(out):
    lo, hi = '2026-08-31', '2026-09-21'                                       # the archive of the last months only
    for q, f in ((1, 'raw'), (6, 'raw'), (9, 'raw'), (39, 'raw'), (11, 'log1p')):
        S = [str(s['key']) for s in json.loads(get(f'https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/{q}.json'))['station'] if s.get('active')][:220]

        def ask(i):
            b = get(f'https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/{q}/station/{i}/period/latest-months/data.csv', missing=True).decode('utf-8-sig', 'replace'); r = [x.split(';') for x in b.splitlines()]; r = [x for x in r if len(x) > 2 and re.fullmatch(r'\d{4}-\d\d-\d\d', x[0]) and lo <= x[0] < hi]
            return i, (np.array([f'{x[0]}T{x[1]}' for x in r], 'datetime64[s]') if r else [], number([x[2] for x in r]))
        store(out, f'smhi_{q}', grid(lo, hi, 'h'), {k: v for k, v in many(ask, S, 6) if len(v[0]) > 100}, f, 'SMHI, CC BY 4.0')


def gb(out):
    for q, f, p in (('flow', 'log1p', 3), ('temperature', 'raw', 3), ('wind', 'raw', 3)):
        lo, hi = PERIODS[p]; d = json.loads(get(f'https://environment.data.gov.uk/flood-monitoring/id/measures?parameter={q}&_limit=10000'))['items']; ids = sorted(m['@id'].rsplit('/', 1)[-1] for m in d if m.get('period') == 900)[:300]

        def ask(i):
            b = get(f'https://environment.data.gov.uk/flood-monitoring/id/measures/{i}/readings.csv?startdate={lo}&enddate={hi}&_limit=9000', missing=True); r = pd.read_csv(io.BytesIO(b), dtype=str) if b.strip() else None
            return i, ((pd.to_datetime(r['dateTime'], utc=True).dt.tz_localize(None).values, number(r['value'])) if r is not None and len(r) else ([], []))
        store(out, f'gb_{q}', grid(lo, hi, '30min'), {k: v for k, v in many(ask, ids, 10) if len(v[0]) > 100}, f, 'Environment Agency, Open Government Licence v3.0')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../../data_atlas'); ap.add_argument('--source', required=True); a = ap.parse_args(); o = Path(a.out); o.mkdir(parents=True, exist_ok=True); globals()[a.source](o)
