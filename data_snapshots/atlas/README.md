# Atlas of sensor networks (training only)

330 networks written by `experiments/evidence_pool/fetch_atlas.py`, used only to train the networks with a clock (`train_clock.py`); no test is scored on them.
Every file `<name>.npz` holds `V` (instants x stations, float32; `log1p` of the reading where `transform` says so), `ts` (UTC instants), `ids` (station identifiers),
`transform` and `source`: one quantity in one region over three weeks before September 2026 (12 Jan, 6 Apr, 15 Jun and 3 Aug 2026; SMHI from September).

| files | source | terms |
|---|---|---|
| `iem_*` (272) | Iowa Environmental Mesonet, archive of airport weather reports (temperature, dew point, humidity, wind speed, pressure, visibility) in 23 regions of the world | free use, credit the IEM |
| `usgs_*` (31) | US Geological Survey, National Water Information System (levels, flow, water temperature, conductance, pH, turbidity, ...) | public domain |
| `airnow_*` (18) | US EPA AirNow, preliminary data (ozone, particles, gases, weather at the sites) | public, preliminary and not validated |
| `noaa_*` (4) | NOAA Tides and Currents, meteorological and water-temperature sensors at the tide stations | public domain |
| `smhi_*` (5) | Swedish Meteorological and Hydrological Institute, open data | CC BY 4.0 |

None of the twelve networks of the third test is in the atlas. Three of them share sites with networks of other quantities here: the tide stations of `us_tide`
(air pressure, temperature and wind of `noaa_*`), sites of `us_ozone` (other pollutants of `airnow_*`) and stations of `se_wind` (other quantities of `smhi_*`).
