"""Data of the third test: twelve sensor networks in seven countries that no network of this study has seen (PROTOCOL.md, third test).

    python fetch_third.py --part choice --out ../../data_snapshots/third            before the protocol: the days on which stations and input sensors are chosen
    python fetch_third.py --part test --out ../../data_snapshots/third              after the protocol was published: the days of the test
    --nets ca_flow,...   some of the networks only
All services are public and need no account. A reading belongs to an instant of the time grid if it is the closest one and at most half a step away. Services that return longer
files are cut to the days that were asked for before anything else is done with them. The first part keeps the stations with readings on at least 80% of the grid, at most 240 of
them (drawn at random with a fixed seed); the second part asks for the same stations only.
Writes <name>_<part>.npz (V, ts, ids, lat, lon) and <name>_<part>.json (source, licence, time of download, counts, content digest).
"""
import argparse, csv, gzip, hashlib, io, json, re, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

DAYS = {'choice': ('2026-11-26', '2026-12-03'), 'test': ('2026-12-03', '2026-12-24')}                # the second bound is excluded
EARLIER = {'gb_wind': 30}                                         # days; the metered output of British wind farms is published three to four weeks later
MOST, SEED, HEAD = 240, 20261226, {'User-Agent': 'research-script/1.0'}
NETS = {   # quantity, place, unit, transform, grid, days per window, licence
    'ca_flow': ('river flow', 'Canada', 'm3/s', 'log1p', '30min', 3, 'Environment and Climate Change Canada Data Servers End-use Licence'),
    'gb_level': ('river level', 'England', 'm', 'raw', '30min', 3, 'Open Government Licence v3.0'),
    'de_level': ('waterway level', 'Germany', 'cm', 'raw', '30min', 3, 'Data licence Germany - Zero - 2.0'),
    'us_tide': ('sea level', 'United States', 'm', 'raw', '30min', 3, 'public domain (NOAA)'),
    'gb_wind': ('output of wind farms', 'Great Britain', 'MWh per half hour', 'raw', '30min', 3, 'BMRS data licence (Elexon)'),
    'at_humid': ('relative humidity', 'Austria', '%', 'raw', '30min', 3, 'CC BY 4.0 (GeoSphere Austria)'),
    'us_speed': ('speed of road traffic', 'New York City', 'mph', 'raw', '30min', 3, 'NYC Open Data terms of use'),
    'in_pm25': ('fine particles', 'India', 'ug/m3', 'log1p', 'h', 7, 'CC BY 4.0 (OpenAQ, Central Pollution Control Board)'),
    'us_ozone': ('ozone', 'North America', 'ppb', 'raw', 'h', 7, 'public, preliminary data (AirNow)'),
    'se_wind': ('wind speed', 'Sweden', 'm/s', 'raw', 'h', 7, 'CC BY 4.0 (SMHI)'),
    'us_dew': ('dew point', 'Midwest of the United States', 'degF', 'raw', 'h', 7, 'public domain (Iowa Environmental Mesonet)'),
    'us_wave': ('wave height', 'oceans and lakes around the United States', 'm', 'raw', 'h', 7, 'public domain (NOAA)'),
}


def get(url, tries=6, missing=False, timeout=120):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404) and missing:
                return b''
            if i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(1.5 * (i + 1))


def many(f, items, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(f, items))


def on_grid(ts, t, v):
    """Values v at times t on the grid ts: the closest reading, at most half a step away."""
    t = np.asarray(t, 'datetime64[s]').astype('int64'); v = np.asarray(v, float); ok = np.isfinite(v); t, v = t[ok], v[ok]; g = ts.astype('int64'); out = np.full(len(g), np.nan, 'float32')
    if len(t):
        o = np.argsort(t, kind='stable'); t, v = t[o], v[o]; i = np.searchsorted(t, g); a, b = (i - 1).clip(0, len(t) - 1), i.clip(0, len(t) - 1); k = np.where(np.abs(t[a] - g) <= np.abs(t[b] - g), a, b); near = np.abs(t[k] - g) <= (g[1] - g[0]) // 2; out[near] = v[k[near]]
    return out


def number(x):
    return pd.to_numeric(pd.Series(x), errors='coerce').to_numpy(float)


# ---- every network: stations() -> {id: (lat, lon)}; readings(ids, first day, day after the last) -> {id: (times, values)}
def ca_stations():
    d = pd.read_csv(io.BytesIO(get('https://dd.weather.gc.ca/today/hydrometric/doc/hydrometric_StationList.csv'))); return {r.iloc[0]: (r.iloc[2], r.iloc[3]) for _, r in d.iterrows()}


def ca_flow(ids, lo, hi):
    def ask(c):
        d = pd.read_csv(io.BytesIO(get('https://wateroffice.ec.gc.ca/services/real_time_data/csv/inline?' + '&'.join(f'stations[]={i}' for i in c) + f'&parameters[]=47&start_date={lo}%2000:00:00&end_date={hi}%2000:00:00', timeout=300)), dtype=str); s = d.columns[0]
        return {k: (pd.to_datetime(g['Date'], utc=True).dt.tz_localize(None).values, number(g.iloc[:, 3])) for k, g in d.groupby(s)}
    return {k: v for p in many(ask, [ids[i:i + 20] for i in range(0, len(ids), 20)], 4) for k, v in p.items()}


def gb_stations():
    d = json.loads(get('https://environment.data.gov.uk/flood-monitoring/id/measures?parameter=level&qualifier=Stage&_limit=10000')); return {m['@id'].rsplit('/', 1)[-1]: (np.nan, np.nan) for m in d['items'] if m.get('period') == 900 and str(m.get('unitName', '')).startswith('m')}


def gb_level(ids, lo, hi):
    def ask(i):
        b = get(f'https://environment.data.gov.uk/flood-monitoring/id/measures/{i}/readings.csv?startdate={lo}&enddate={hi}&_limit=9000', missing=True)
        d = pd.read_csv(io.BytesIO(b), dtype=str) if b.strip() else None; return i, ((pd.to_datetime(d['dateTime'], utc=True).dt.tz_localize(None).values, number(d['value'])) if d is not None and len(d) else ([], []))
    return dict(many(ask, ids, 12))


def de_stations():
    d = json.loads(get('https://www.pegelonline.wsv.de/webservices/rest-api/v2/stations.json?includeTimeseries=true&timeseries=W')); return {s['uuid']: (s.get('latitude', np.nan), s.get('longitude', np.nan)) for s in d if s['timeseries']}


def de_level(ids, lo, hi):
    def ask(i):
        b = get(f'https://www.pegelonline.wsv.de/webservices/rest-api/v2/stations/{i}/W/measurements.json?start={lo}T00:00Z&end={hi}T00:00Z', missing=True); d = json.loads(b) if b else []
        return i, (pd.to_datetime([x['timestamp'] for x in d], utc=True).tz_localize(None).values if d else [], [x['value'] for x in d])
    return dict(many(ask, ids, 6))


def tide_stations():
    d = json.loads(get('https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels&units=metric')); return {s['id']: (s['lat'], s['lng']) for s in d['stations'] if not s.get('greatlakes')}


def us_tide(ids, lo, hi):
    last = str(np.datetime64(hi) - np.timedelta64(1, 'D'))

    def ask(i):
        b = get(f'https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_level&begin_date={lo.replace("-", "")}&end_date={last.replace("-", "")}&datum=STND&station={i}&time_zone=gmt&units=metric&format=csv', missing=True)
        d = [x.split(',') for x in b.decode().splitlines() if re.match(r'\d{4}-', x)]; return i, (np.array([x[0].replace(' ', 'T') for x in d], 'datetime64[s]') if d else [], number([x[1] for x in d]))
    return dict(many(ask, ids, 6))


def wind_stations():
    return {x['elexonBmUnit']: (np.nan, np.nan) for x in json.loads(get('https://data.elexon.co.uk/bmrs/api/v1/reference/bmunits/all')) if x['fuelType'] == 'WIND' and float(x['generationCapacity'] or 0) >= 5}


def gb_wind(ids, lo, hi):
    days = np.arange(np.datetime64(lo), np.datetime64(hi)).astype(str).tolist(); part = [days[i:i + 7] for i in range(0, len(days), 7)]

    def ask(i):
        d = [x for p in part for x in json.loads(get(f'https://data.elexon.co.uk/bmrs/api/v1/datasets/B1610/stream?settlementDateFrom={p[0]}&settlementDateTo={p[-1]}&settlementPeriodFrom=1&settlementPeriodTo=50&bmUnit={urllib.parse.quote(i)}', missing=True) or b'[]')]
        return i, (np.array([x['halfHourEndTime'] for x in d], 'datetime64[s]') - np.timedelta64(30, 'm') if d else [], [x['quantity'] for x in d])
    return dict(many(ask, ids, 6))


def at_stations():
    d = json.loads(get('https://dataset.api.hub.geosphere.at/v1/station/historical/tawes-v1-10min/metadata')); return {str(s['id']): (s['lat'], s['lon']) for s in d['stations'] if s.get('is_active')}


def at_humid(ids, lo, hi):
    def ask(c):
        b = get(f'https://dataset.api.hub.geosphere.at/v1/station/historical/tawes-v1-10min?parameters=RF&station_ids={",".join(c)}&start={lo}T00:00&end={hi}T00:00&output_format=csv', timeout=300); d = pd.read_csv(io.BytesIO(b), dtype={'station': str})
        return {k: (pd.to_datetime(g['time'], utc=True).dt.tz_localize(None).values, number(g['RF'])) for k, g in d.groupby('station')}
    r = {}
    for p in [ids[i:i + 40] for i in range(0, len(ids), 40)]:                  # one request after the other: the service limits their number
        r |= ask(p); time.sleep(1)
    return r


def speed_rows(lo, hi):
    out, k = [], 0
    while True:
        q = urllib.parse.urlencode({'$select': 'id,speed,status,data_as_of', '$where': f"data_as_of >= '{lo}T00:00:00' and data_as_of < '{hi}T00:00:00'", '$order': 'data_as_of,id', '$limit': 50000, '$offset': k}); d = pd.read_csv(io.BytesIO(get(f'https://data.cityofnewyork.us/resource/i4gi-tjb9.csv?{q}', timeout=300)), dtype=str); out.append(d); k += len(d)
        if len(d) < 50000:
            return pd.concat(out)


def us_speed(ids, lo, hi):
    d = speed_rows(lo, hi); d = d[~d['status'].str.startswith('-', na=False)]; return {k: (pd.to_datetime(g['data_as_of']).values, number(g['speed'])) for k, g in d.groupby('id')}


def aq_stations():
    """OpenAQ keeps no public list of its stations; those with a file for the first day of the first part are read once, and India's are kept (the name ends with the authority)."""
    x, ids, tok = '', [], ''; B = 'https://openaq-data-archive.s3.amazonaws.com/'
    while True:
        x = get(B + '?list-type=2&delimiter=/&prefix=records/csv.gz/&max-keys=1000' + (f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')).decode(); ids += [int(i) for i in re.findall(r'<Prefix>records/csv.gz/locationid=(\d+)/</Prefix>', x)]; m = re.search(r'<NextContinuationToken>(.*?)</NextContinuationToken>', x)
        if not m:
            break
        tok = m.group(1)

    def one(i):
        b = get(f'{B}records/csv.gz/locationid={i}/year=2026/month=11/location-{i}-20261127.csv.gz', missing=True); r = next(csv.DictReader(io.StringIO(gzip.decompress(b).decode())), None) if b else None
        return (str(i), (float(r['lat'] or 0), float(r['lon'] or 0))) if r and re.search(r' - ([A-Z]*PCB|[A-Z]*PCC|IMD|IITM)\b', r['location']) else None
    return dict(x for x in many(one, sorted(i for i in ids if i < 30000), 48) if x)


def in_pm25(ids, lo, hi):
    one = np.timedelta64(1, 'D'); days = np.arange(np.datetime64(lo) - one, np.datetime64(hi) + one).astype(str)                                                        # files are cut at local midnight

    def ask(a):
        i, d = a; b = get(f'https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid={i}/year={d[:4]}/month={d[5:7]}/location-{i}-{d.replace("-", "")}.csv.gz', missing=True); r = pd.read_csv(io.BytesIO(gzip.decompress(b)), dtype=str) if b else None
        if r is None:
            return i, [], []
        r = r[r['parameter'] == 'pm25']; v = number(r['value']); return i, pd.to_datetime(r['datetime'], utc=True).dt.tz_localize(None).values.astype('datetime64[s]'), np.where(v >= 0, v, np.nan)
    P = {}
    for i, t, v in many(ask, [(i, d) for i in ids for d in days], 48):
        P.setdefault(i, []).append((np.asarray(t, 'datetime64[s]'), np.asarray(v, float)))
    return {i: (np.concatenate([t for t, _ in p]), np.concatenate([v for _, v in p])) for i, p in P.items()}


def ozone_rows(lo, hi):
    hours = pd.date_range(lo, hi, freq='h', inclusive='left')

    def ask(h):
        b = get(f'https://files.airnowtech.org/airnow/{h:%Y}/{h:%Y%m%d}/HourlyData_{h:%Y%m%d%H}.dat', missing=True).decode('latin-1'); return [(f[2], h.to_datetime64(), float(f[7])) for f in (x.split('|') for x in b.splitlines()) if len(f) > 7 and f[5] == 'OZONE' and f[7]]
    return pd.DataFrame([r for p in many(ask, hours, 12) for r in p], columns=['id', 't', 'v'])


def us_ozone(ids, lo, hi):
    d = ozone_rows(lo, hi); return {k: (g['t'].values, np.where(g['v'] >= 0, g['v'], np.nan)) for k, g in d.groupby('id')}


def se_stations():
    d = json.loads(get('https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/4.json')); return {str(s['key']): (s['latitude'], s['longitude']) for s in d['station'] if s.get('active')}


def se_wind(ids, lo, hi):
    a, z = np.datetime64(lo), np.datetime64(hi)

    def ask(i):
        b = get(f'https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/4/station/{i}/period/latest-months/data.csv', missing=True).decode('utf-8-sig', 'replace'); r = [x.split(';') for x in b.splitlines()]; r = [x for x in r if len(x) > 2 and re.fullmatch(r'\d{4}-\d\d-\d\d', x[0]) and re.fullmatch(r'\d\d:\d\d:\d\d', x[1])]
        t = np.array([f'{x[0]}T{x[1]}' for x in r], 'datetime64[s]'); k = (t >= a) & (t < z) if len(r) else []; return i, (t[k], number([x[2] for x, u in zip(r, k) if u])) if len(r) else ([], [])
    return dict(many(ask, ids, 6))


def dew_stations():
    S = {}
    for n in ('IA', 'IL', 'IN', 'MI', 'MN', 'MO', 'OH', 'WI'):
        S |= {f['id']: (f['geometry']['coordinates'][1], f['geometry']['coordinates'][0]) for f in json.loads(get(f'https://mesonet.agron.iastate.edu/geojson/network/{n}_ASOS.geojson'))['features'] if f['properties'].get('archive_end') is None}
    return S


def us_dew(ids, lo, hi):
    def ask(c):
        a, b = pd.Timestamp(lo), pd.Timestamp(hi); q = '&'.join(f'station={i}' for i in c) + f'&data=dwpf&year1={a.year}&month1={a.month}&day1={a.day}&year2={b.year}&month2={b.month}&day2={b.day}&tz=Etc/UTC&format=onlycomma&latlon=no&missing=empty&trace=empty&report_type=3'
        d = pd.read_csv(io.BytesIO(get('https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?' + q, timeout=300)), dtype=str); return {k: (pd.to_datetime(g['valid']).values, number(g['dwpf'])) for k, g in d.groupby('station')}
    r = {}
    for p in [ids[i:i + 40] for i in range(0, len(ids), 40)]:
        r |= ask(p); time.sleep(2)
    return r


def wave_stations():
    x = get('https://www.ndbc.noaa.gov/activestations.xml').decode('utf-8', 'replace'); return {m[1].upper(): (float(m[2]), float(m[3])) for m in re.finditer(r'<station id="(\w+)" lat="([-\d.]+)" lon="([-\d.]+)"[^>]*type="buoy" met="y"', x)}


def us_wave(ids, lo, hi):
    a, z = np.datetime64(lo), np.datetime64(hi)

    def ask(i):
        r = [x.split() for x in get(f'https://www.ndbc.noaa.gov/data/realtime2/{i}.txt', missing=True).decode('latin-1').splitlines() if x[:1] not in ('#', '')]
        t = np.array([f'{x[0]}-{x[1]}-{x[2]}T{x[3]}:{x[4]}' for x in r], 'datetime64[s]'); k = (t >= a) & (t < z) if len(r) else []; return i, (t[k], number([x[8] for x, u in zip(r, k) if u])) if len(r) else ([], [])
    return dict(many(ask, ids, 6))


STATIONS = dict(ca_flow=ca_stations, gb_level=gb_stations, de_level=de_stations, us_tide=tide_stations, gb_wind=wind_stations, at_humid=at_stations, us_speed=None, in_pm25=aq_stations, us_ozone=None, se_wind=se_stations, us_dew=dew_stations, us_wave=wave_stations)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', choices=DAYS, required=True); ap.add_argument('--out', default='../../data_snapshots/third'); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--ask', type=int, default=420, help='largest number of stations that the first part asks for'); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in a.nets.split(','):
        t0 = time.time(); shift = np.timedelta64(EARLIER.get(n, 0), 'D'); lo, hi = (str(np.datetime64(d) - shift) for d in DAYS[a.part]); ts = pd.date_range(lo, hi, freq=NETS[n][4], inclusive='left').values.astype('datetime64[s]'); rng = np.random.default_rng([SEED, list(NETS).index(n)])
        if a.part == 'choice':
            place = STATIONS[n]() if STATIONS[n] else {}; ids = sorted(place); ids = sorted(rng.choice(ids, a.ask, replace=False).tolist()) if len(ids) > a.ask else ids
        else:
            old = np.load(out / f'{n}_choice.npz'); ids = [str(i) for i in old['ids']]; place = {i: (x, y) for i, x, y in zip(ids, old['lat'], old['lon'])}
        R = globals()[n](ids, lo, hi); ids = ids or sorted(R); V = np.stack([on_grid(ts, *R.get(i, ([], []))) for i in ids], 1); asked = len(ids)
        if a.part == 'choice':
            use = np.flatnonzero((np.isfinite(V).mean(0) >= .8) & (np.nanmax(np.where(np.isfinite(V), V, -np.inf), 0) > np.nanmin(np.where(np.isfinite(V), V, np.inf), 0))); use = np.sort(rng.choice(use, MOST, replace=False)) if len(use) > MOST else use; V, ids = V[:, use], [ids[i] for i in use]
        np.savez_compressed(out / f'{n}_{a.part}.npz', V=V, ts=ts, ids=np.array(ids), lat=np.array([place.get(i, (np.nan, np.nan))[0] for i in ids], float), lon=np.array([place.get(i, (np.nan, np.nan))[1] for i in ids], float))
        meta = dict(zip(('quantity', 'place', 'unit', 'transform', 'grid', 'days', 'licence'), NETS[n])) | dict(fetched=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), first=str(ts[0]), last=str(ts[-1]), rows=len(ts), asked=asked, stations=len(ids), stations_with_data=int(np.isfinite(V).any(0).sum()), observed=float(np.isfinite(V).mean()), digest=hashlib.sha256(np.ascontiguousarray(V).tobytes()).hexdigest()[:16])
        (out / f'{n}_{a.part}.json').write_text(json.dumps(meta, indent=1)); print(n, {k: meta[k] for k in ('asked', 'stations', 'stations_with_data', 'observed', 'digest')}, f'median {np.nanmedian(V):.3g}, range {np.nanmin(V):.3g} to {np.nanmax(V):.3g}', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
