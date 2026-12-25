# Data snapshots

Readings of seven public sensor networks, as downloaded for the studies in this repository. The files are frozen, because the publishers
revise recent values. `experiments/evidence_pool` uses `v16`, `v17` and `second`; `v10` belongs to an earlier study.

| file name | quantity | publisher and source | terms of use |
|---|---|---|---|
| `usgs_ny*`, `usgs_wa*`, `usgs_q*` | river discharge in cubic feet per second (New York, Washington, Pennsylvania) | U.S. Geological Survey, National Water Information System, <https://waterservices.usgs.gov/>, <https://doi.org/10.5066/F7P55KJN> | public domain. Credit: U.S. Geological Survey |
| `dwd_p*`, `dwd_t2m*` | air pressure at station height in hPa, air temperature in degrees Celsius | Deutscher Wetterdienst, Climate Data Center, <https://opendata.dwd.de/climate_environment/CDC/> | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Based on data from Deutscher Wetterdienst, values placed on a common time grid |
| `aurn_pm25*`, `aurn_no2*` | fine particles and nitrogen dioxide in micrograms per cubic metre | Defra and the Devolved Administrations, UK-AIR, <https://uk-air.defra.gov.uk/> | © Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) (OGL) |

**Format.** Every `.npz` file holds `V` (time, station; 32-bit floating point), `ts` (UTC) and `ids` (station numbers); the files of `v10`, `v16` and
`v17` also hold `lat` and `lon`. The `.json` file of the same name describes the origin of the file. In `v16`, `v17` and `second` it also contains the
first 16 characters of the SHA-256 digest of `V`. The scripts that made the files are `fetch_v9.py`, `fetch_v10.py`, `fetch_v16.py` and `fetch_v17.py` in
`experiments/lifted_cavity`, and `fetch_second.py` in `experiments/evidence_pool`.

**What was changed.** The values were not altered. They were placed on a common time grid (30 minutes for rivers, one hour otherwise), and missing values
are `NaN`. When the networks were chosen, stations with readings at less than 75% of the times were left out. `second` contains the readings of the test targets
and their input sensors only; the other columns are empty. Negative values of the air-quality networks are kept here and are treated as missing when the
data are read.

The recent values are provisional and may be revised by the publishers, who are not responsible for this copy.
