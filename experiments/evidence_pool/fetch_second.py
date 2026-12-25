"""Data of the second test: the seven sensor networks from 13 October to 23 December 2026 (UTC).

    python fetch_second.py --out ../../data_snapshots/second [--nets usgs_ny_f,...]
Stations, their order and the time grids are those of the snapshots of the first test (data_snapshots/v16 and v17), whose sources are
fetch_v9.py and fetch_v10.py. Rivers: legacy NWIS instantaneous-value service, 10 gauges per request. Weather: the 'recent' archives of
Deutscher Wetterdienst. Air quality: the site files of 2026 of the UK network. Only the test targets and their input sensors are
fetched; all other stations, and stations without new data, keep missing values.
Writes <name>.npz (V, ts, ids: the new rows only) and <name>.json (source, time of download, counts, content digest).
--missing: ask again for the stations of a stored network that have no new data, because the server did not answer, and add them.
--check: fetch the last days of the first snapshots instead and compare them with the stored values; no file is written.
"""
import argparse, hashlib, io, json, sys, time, warnings, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import data                                                       # puts experiments/lifted_cavity on the path
import fetch_v9
from fetch_v9 import AURN, DWD, parse_rdb, place
from fetch_v10 import DWD_P

FROM, TO = '2026-10-13', '2026-12-24'                             # the second bound is excluded
CHECK = {'usgs': ('2026-10-08', '2026-10-13'), 'dwd': ('2026-10-01', '2026-10-11'), 'aurn': ('2026-10-01', '2026-10-11')}
IV = 'https://nwis.waterservices.usgs.gov/nwis/iv/?format=rdb&parameterCd=00060&startDT={}&endDT={}&sites='


def get(url):
    return fetch_v9.get(url, tries=8)


def needed(net):
    """Columns of the 48 test targets and of their input sensors."""
    mod, folder = data.NETS[net]; nbr = mod.load(net, folder)['nbr']; t = mod.new_targets(len(nbr), data.PANEL_SEED[net])[0]
    return sorted(set(t) | {int(i) for i in nbr[t].ravel()})


def usgs(ids, ts):
    day = np.timedelta64(1, 'D'); a, b = str(ts[0].astype('datetime64[D]') - day), str(ts[-1].astype('datetime64[D]') + day); url = IV.format(a, b)
    with ThreadPoolExecutor(6) as ex:
        parts = list(ex.map(lambda c: parse_rdb(get(url + ','.join(c)).decode('utf-8', 'replace')), [ids[i:i + 10] for i in range(0, len(ids), 10)]))
    d = {k: v for p in parts for k, v in p.items()}
    return url, [place(ts, *d[s]) if s in d else None for s in ids]


def dwd(ids, ts, kind, col, folder):
    def one(s):
        try:
            zf = zipfile.ZipFile(io.BytesIO(get(f'{folder}stundenwerte_{kind}_{s}_akt.zip')))
        except Exception as e:
            print('no file', s, repr(e)[:80], flush=True); return None
        d = pd.read_csv(zf.open([n for n in zf.namelist() if n.startswith('produkt')][0]), sep=';', skipinitialspace=True)
        v = np.array(d[col], float); v[v <= -999] = np.nan
        return place(ts, pd.to_datetime(d['MESS_DATUM'].astype(str), format='%Y%m%d%H').values.astype('datetime64[s]'), v)
    with ThreadPoolExecutor(6) as ex:
        return folder, list(ex.map(one, ids))


def aurn(ids, ts, param):
    import rdata
    warnings.filterwarnings('ignore', module='rdata')

    def one(s):
        try:
            d = rdata.read_rda(io.BytesIO(get(f'{AURN}{s}_2026.RData')))[f'{s}_2026']
        except Exception as e:
            print('no file', s, repr(e)[:80], flush=True); return None
        return place(ts, np.asarray(d['date'], float).astype('int64').astype('datetime64[s]'), np.asarray(d[param], float)) if param in d.columns else None
    with ThreadPoolExecutor(6) as ex:
        return AURN, list(ex.map(one, ids))


SOURCE = {'usgs_ny_f': usgs, 'usgs_wa_f': usgs, 'usgs_q_f': usgs, 'dwd_p_f': lambda i, t: dwd(i, t, 'P0', 'P0', DWD_P), 'dwd_t2m_f': lambda i, t: dwd(i, t, 'TU', 'TT_TU', DWD),
          'aurn_pm25_f': lambda i, t: aurn(i, t, 'PM2.5'), 'aurn_no2_f': lambda i, t: aurn(i, t, 'NO2')}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../../data_snapshots/second'); ap.add_argument('--nets', default=','.join(SOURCE)); ap.add_argument('--check', action='store_true'); ap.add_argument('--missing', action='store_true'); a = ap.parse_args(); out = Path(a.out)
    for n in a.nets.split(','):
        t0 = time.time(); old = np.load(data.NETS[n][1] / f'{n}.npz', allow_pickle=True); ids = [str(i) for i in old['ids']]; use = needed(n); before = np.load(out / f'{n}.npz')['V'] if a.missing else None; lo, hi = CHECK[n.split('_')[0]] if a.check else (FROM, TO)
        ask = use if before is None else [i for i in use if not np.isfinite(before[:, i]).any()]
        ts = pd.date_range(lo, hi, freq='30min' if n.startswith('usgs') else 'h', inclusive='left').values.astype('datetime64[s]'); url, cols = SOURCE[n]([ids[i] for i in ask], ts); V = np.full((len(ts), len(ids)), np.nan, 'float32') if before is None else before
        for i, c in zip(ask, cols):
            if c is not None:
                V[:, i] = c
        if a.check:
            t = old['ts'].astype('datetime64[s]'); i = np.searchsorted(t, ts); assert (t[i] == ts).all(); W = old['V'][i][:, use]; V = V[:, use]; f, h = np.isfinite(V), np.isfinite(W)
            print(n, V.shape, f'stored {h.mean():.4f}, fetched {f.mean():.4f}, both {(f & h).mean():.4f} | equal among both {np.isclose(V[f & h], W[f & h], rtol=1e-5).mean():.5f} | {time.time() - t0:.0f}s', flush=True); continue
        out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / f'{n}.npz', V=V, ts=ts, ids=old['ids'])
        meta = dict(source=url, fetched=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), first=str(ts[0]), last=str(ts[-1]), rows=len(ts), stations=len(ids), fetched_stations=len(use), stations_with_new_data=int(np.isfinite(V).any(0).sum()),
                    observed=float(np.isfinite(V[:, use]).mean()), last_reading=str(ts[np.isfinite(V).any(1)][-1]), digest=hashlib.sha256(np.ascontiguousarray(V).tobytes()).hexdigest()[:16])
        if before is not None:
            meta |= dict(source=json.loads((out / f'{n}.json').read_text())['source'], first_fetched=json.loads((out / f'{n}.json').read_text())['fetched'], fetched_again=[ids[i] for i in ask])
        (out / f'{n}.json').write_text(json.dumps(meta, indent=1)); print(n, meta, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
