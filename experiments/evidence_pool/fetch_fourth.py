"""Data of the fourth test: seven sensor networks that no part of this study has used, neither for training (atlas), nor for development, nor in an earlier test.

    python fetch_fourth.py --part choice --out ../../data_snapshots/fourth           before the protocol: the days on which stations and input sensors are chosen
    python fetch_fourth.py --part test --out ../../data_snapshots/fourth             after the protocol was published: the days of the test
    --nets ie_level,...   some of the networks only
All services are public and need no account. The rules are those of fetch_third.py: a reading belongs to an instant of the time grid if it is the closest one and at most half a
step away; the first part keeps the stations with readings on at least 80% of the grid (at most 240, drawn with a fixed seed), and the second part asks for the same stations.
Times are UTC; the stations of SCAN report in their local standard time and those of Greater Wellington in New Zealand standard time (UTC+12), which is undone here.
"""
import argparse, hashlib, io, json, re, time, urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
from fetch_third import get, many, number, on_grid

DAYS = {'choice': ('2026-11-29', '2026-12-06'), 'test': ('2026-12-06', '2026-12-27')}                # the second bound is excluded
EARLIER = {}
MOST, SEED = 240, 20261227
NETS = {   # quantity, place, unit, transform, grid, days per window, licence
    'ie_level': ('river and lake level', 'Ireland', 'm', 'raw', '30min', 3, 'waterlevel.ie (Office of Public Works), reuse with reference to waterlevel.ie'),
    'fr_level': ('river level', 'France', 'mm', 'raw', '30min', 3, "Licence Ouverte 2.0 (Hub'eau, Vigicrues)"),
    'nz_flow': ('river flow', 'Wellington region, New Zealand', 'm3/s', 'log1p', '30min', 3, 'Greater Wellington Regional Council, open data'),
    'sg_temp': ('air temperature', 'Singapore', 'degC', 'raw', '30min', 3, 'Singapore Open Data Licence 1.0 (National Environment Agency)'),
    'us_soil': ('soil moisture at 5 cm', 'United States (SCAN)', '%', 'raw', 'h', 7, 'public domain (USDA NRCS)'),
    'fi_pm25': ('fine particles', 'Finland', 'ug/m3', 'log1p', 'h', 7, 'CC BY 4.0 (Finnish Meteorological Institute)'),
    'ch_temp': ('air temperature', 'Switzerland', 'degC', 'raw', 'h', 7, 'open data of MeteoSwiss, with reference to the source'),
}
utc = lambda s: pd.to_datetime(pd.Series(s), utc=True).dt.tz_convert(None).values.astype('datetime64[s]')


def ie_stations():
    g = json.loads(get('https://waterlevel.ie/geojson/latest/'))
    return {f['properties']['station_ref']: tuple(f['geometry']['coordinates'][1::-1]) for f in g['features'] if f['properties'].get('sensor_ref') == '0001'}


def ie_level(ids, lo, hi):
    def ask(i):
        rows = [r.split(',') for r in get(f'https://waterlevel.ie/data/month/{int(i):05d}_0001.csv', missing=True).decode(errors='ignore').strip().splitlines()[1:]]; rows = [r for r in rows if len(r) >= 2]
        return i, (utc([r[0] + 'Z' for r in rows]) if rows else np.array([], 'datetime64[s]'), number([r[1] for r in rows]))
    return dict(many(ask, ids))


def fr_stations():
    out, url = {}, 'https://hubeau.eaufrance.fr/api/v2/hydrometrie/referentiel/stations?format=json&en_service=true&size=10000&fields=code_station,latitude_station,longitude_station'
    while url:
        j = json.loads(get(url)); out |= {s['code_station']: (s['latitude_station'], s['longitude_station']) for s in j['data'] if s.get('latitude_station') is not None}; url = j.get('next')
    return out


def fr_level(ids, lo, hi):
    def ask(i):
        t, v, url = [], [], f'https://hubeau.eaufrance.fr/api/v2/hydrometrie/observations_tr?code_entite={i}&grandeur_hydro=H&date_debut_obs={lo}&date_fin_obs={hi}&size=20000&fields=date_obs,resultat_obs&sort=asc'
        while url:
            j = json.loads(get(url, missing=True) or b'{}'); d = j.get('data', []); t += [x['date_obs'] for x in d]; v += [x['resultat_obs'] for x in d]; url = j.get('next') if d else None
        return i, (utc(t) if t else np.array([], 'datetime64[s]'), v)
    return dict(many(ask, ids))


NZ = 'https://hilltop.gw.govt.nz/Data.hts?Service=Hilltop'


def nz_stations():
    x = get(NZ + '&Request=SiteList&Measurement=Flow&Location=LatLong').decode(errors='ignore')
    return {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r'<Site Name="([^"]+)">\s*<Latitude>([-\d.]+)</Latitude>\s*<Longitude>([-\d.]+)</Longitude>', x)}


def nz_flow(ids, lo, hi):
    a, b = (str(np.datetime64(lo) + np.timedelta64(12, 'h')), str(np.datetime64(hi) + np.timedelta64(12, 'h')))                     # New Zealand standard time
    def ask(i):
        e = re.findall(r'<E><T>([^<]+)</T><I1>([^<]+)</I1></E>', get(f"{NZ}&Request=GetData&Site={urllib.parse.quote(i)}&Measurement=Flow&From={a}&To={b}", missing=True).decode(errors='ignore'))
        return i, (np.array([np.datetime64(t) for t, _ in e], 'datetime64[s]') - np.timedelta64(12, 'h'), number([x for _, x in e]))
    return dict(many(ask, ids, workers=4))


SG = 'https://api.data.gov.sg/v1/environment/air-temperature?date='


def sg_stations():
    return {s['id']: (s['location']['latitude'], s['location']['longitude']) for s in json.loads(get(SG + '2026-12-01'))['metadata']['stations']}


def sg_temp(ids, lo, hi):
    days = pd.date_range(pd.Timestamp(lo) - pd.Timedelta(days=1), hi, freq='D')                                                   # Singapore is eight hours ahead of UTC
    def ask(d):
        return [(it['timestamp'], r['station_id'], r['value']) for it in json.loads(get(SG + f'{d:%Y-%m-%d}'))['items'] for r in it['readings']]
    rows = pd.DataFrame([r for day in many(ask, days, workers=2) for r in day], columns=['t', 'id', 'v']); rows['t'] = utc(rows['t'])
    return {i: (g['t'].values.astype('datetime64[s]'), g['v'].astype(float).values) for i, g in rows.groupby('id') if i in set(ids or rows['id'])}


AWDB = 'https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/'; TZ = {}


def soil_stations():
    s = json.loads(get(AWDB + 'stations?stationTriplets=*:*:SCAN&elements=SMS:-2:*')); TZ.update({x['stationTriplet']: x.get('dataTimeZone') or 0. for x in s})
    return {x['stationTriplet']: (x['latitude'], x['longitude']) for x in s}


def us_soil(ids, lo, hi):
    if not TZ: soil_stations()
    a, b = str(np.datetime64(lo) - np.timedelta64(1, 'D')), str(np.datetime64(hi) + np.timedelta64(1, 'D'))
    def ask(chunk):
        out = {}
        for s in json.loads(get(AWDB + f"data?stationTriplets={','.join(chunk)}&elements=SMS:-2:1&duration=HOURLY&beginDate={a}%2000:00&endDate={b}%2000:00", missing=True) or b'[]'):
            for d in s.get('data', []):
                v = d.get('values', []); t = np.array([np.datetime64(x['date'].replace(' ', 'T')) for x in v], 'datetime64[s]') - np.timedelta64(int(round(TZ.get(s['stationTriplet'], 0) * 3600)), 's')
                out[s['stationTriplet']] = (t, [x.get('value', np.nan) for x in v])
        return out
    R = {}
    for r in many(ask, [ids[k:k + 20] for k in range(0, len(ids), 20)], workers=4): R |= r
    return R


def fi_stations():
    return {}                                                                                                                       # the stations come with the readings


def fi_pm25(ids, lo, hi):
    st = pd.date_range(lo, hi, freq='7D', inclusive='left')
    def ask(a):
        b = min(a + pd.Timedelta(days=7), pd.Timestamp(hi)) - pd.Timedelta(hours=1)
        x = get(f'https://opendata.fmi.fi/wfs?service=WFS&version=2.0.0&request=getFeature&storedquery_id=urban::observations::airquality::hourly::simple&starttime={a:%Y-%m-%dT%H:%M:%SZ}&endtime={b:%Y-%m-%dT%H:%M:%SZ}&parameters=PM25_PT1H_avg&bbox=19,59,32,71').decode(errors='ignore')
        return re.findall(r'<gml:pos>([^<]+)</gml:pos>.*?<BsWfs:Time>([^<]+)</BsWfs:Time>.*?<BsWfs:ParameterValue>([^<]+)</BsWfs:ParameterValue>', x, re.S)
    rows = pd.DataFrame([r for w in many(ask, st, workers=2) for r in w], columns=['id', 't', 'v']); rows['id'] = rows['id'].str.split().map(lambda p: '%.5f %.5f' % (float(p[0]), float(p[1]))); rows['t'] = utc(rows['t']); rows['v'] = number(rows['v'])
    return {i: (g['t'].values.astype('datetime64[s]'), g['v'].values) for i, g in rows.groupby('id') if i in set(ids or rows['id'])}


CH = 'https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/'


def ch_stations():
    d = pd.read_csv(io.StringIO(get(CH + 'ogd-smn_meta_stations.csv').decode('latin-1')), sep=';')
    return {r.station_abbr: (r.station_coordinates_wgs84_lat, r.station_coordinates_wgs84_lon) for r in d.itertuples()}


def ch_temp(ids, lo, hi):
    def ask(i):
        s = get(f'{CH}{i.lower()}/ogd-smn_{i.lower()}_h_recent.csv', missing=True).decode('latin-1')
        if 'tre200h0' not in s[:2000]: return i, (np.array([], 'datetime64[s]'), [])
        d = pd.read_csv(io.StringIO(s), sep=';', usecols=['reference_timestamp', 'tre200h0']); t = pd.to_datetime(d['reference_timestamp'], format='%d.%m.%Y %H:%M').values.astype('datetime64[s]')
        return i, (t, pd.to_numeric(d['tre200h0'], errors='coerce').values)
    return dict(many(ask, ids, workers=6))


STATIONS = dict(ie_level=ie_stations, fr_level=fr_stations, nz_flow=nz_stations, sg_temp=sg_stations, us_soil=soil_stations, fi_pm25=fi_stations, ch_temp=ch_stations)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', choices=DAYS, required=True); ap.add_argument('--out', default='../../data_snapshots/fourth'); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--ask', type=int, default=420, help='largest number of stations that the first part asks for'); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in a.nets.split(','):
        t0 = time.time(); lo, hi = DAYS[a.part]; ts = pd.date_range(lo, hi, freq=NETS[n][4], inclusive='left').values.astype('datetime64[s]'); rng = np.random.default_rng([SEED, list(NETS).index(n)])
        if a.part == 'choice':
            place = STATIONS[n](); ids = sorted(place); ids = sorted(rng.choice(ids, a.ask, replace=False).tolist()) if len(ids) > a.ask else ids
        else:
            old = np.load(out / f'{n}_choice.npz'); ids = [str(i) for i in old['ids']]; place = {i: (x, y) for i, x, y in zip(ids, old['lat'], old['lon'])}
        R = globals()[n](ids, lo, hi); ids = ids or sorted(R); asked = len(ids); place = place or {i: tuple(map(float, i.split())) for i in ids}
        V = np.stack([on_grid(ts, *R.get(i, (np.array([], 'datetime64[s]'), []))) for i in ids], 1)
        if a.part == 'choice':
            use = np.flatnonzero((np.isfinite(V).mean(0) >= .8) & (np.nanmax(np.where(np.isfinite(V), V, -np.inf), 0) > np.nanmin(np.where(np.isfinite(V), V, np.inf), 0))); use = np.sort(rng.choice(use, MOST, replace=False)) if len(use) > MOST else use; V, ids = V[:, use], [ids[i] for i in use]
        np.savez_compressed(out / f'{n}_{a.part}.npz', V=V, ts=ts, ids=np.array(ids), lat=np.array([place.get(i, (np.nan, np.nan))[0] for i in ids], float), lon=np.array([place.get(i, (np.nan, np.nan))[1] for i in ids], float))
        meta = dict(zip(('quantity', 'place', 'unit', 'transform', 'grid', 'days', 'licence'), NETS[n])) | dict(fetched=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), first=str(ts[0]), last=str(ts[-1]), rows=len(ts), asked=asked, stations=len(ids), stations_with_data=int(np.isfinite(V).any(0).sum()), observed=float(np.isfinite(V).mean()), digest=hashlib.sha256(np.ascontiguousarray(V).tobytes()).hexdigest()[:16])
        (out / f'{n}_{a.part}.json').write_text(json.dumps(meta, indent=1)); print(n, {k: meta[k] for k in ('asked', 'stations', 'stations_with_data', 'observed', 'digest')}, f'median {np.nanmedian(V):.3g}, range {np.nanmin(V):.3g} to {np.nanmax(V):.3g}', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
