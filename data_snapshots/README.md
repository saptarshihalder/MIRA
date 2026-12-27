# Data snapshots

Readings of public sensor networks, as downloaded for the studies in this repository. The files are frozen, because the publishers
revise recent values. `experiments/evidence_pool` uses `v16`, `v17`, `second`, `third` and `lab`; `v10` belongs to an earlier study. The seven networks of the
table that follows supplied the training data and the first two tests. The twelve networks in `third` are described below.

| file name | quantity | publisher and source | terms of use |
|---|---|---|---|
| `usgs_ny*`, `usgs_wa*`, `usgs_q*` | river discharge in cubic feet per second (New York, Washington, Pennsylvania) | U.S. Geological Survey, National Water Information System, <https://waterservices.usgs.gov/>, <https://doi.org/10.5066/F7P55KJN> | public domain. Credit: U.S. Geological Survey |
| `dwd_p*`, `dwd_t2m*` | air pressure at station height in hPa, air temperature in degrees Celsius | Deutscher Wetterdienst, Climate Data Center, <https://opendata.dwd.de/climate_environment/CDC/> | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Based on data from Deutscher Wetterdienst, values placed on a common time grid |
| `aurn_pm25*`, `aurn_no2*` | fine particles and nitrogen dioxide in micrograms per cubic metre | Defra and the Devolved Administrations, UK-AIR, <https://uk-air.defra.gov.uk/> | © Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) (OGL) |

**The third test** (`third`). `<name>_choice` holds the days on which stations and input sensors were chosen (26 November to 2 December 2026), `<name>_test` the days of the test (3 to 23 December 2026;
wind farms: one month earlier). Stations with readings on fewer than 80% of the first days were left out, and at most 240 were drawn at random.

| file name | quantity | publisher and source | terms of use |
|---|---|---|---|
| `ca_flow` | river flow in cubic metres per second, Canada | Environment and Climate Change Canada, Water Survey of Canada, <https://wateroffice.ec.gc.ca/> | Environment and Climate Change Canada Data Servers End-use Licence |
| `gb_level` | river level in metres, England | Environment Agency, <https://environment.data.gov.uk/flood-monitoring/doc/reference> | Open Government Licence v3.0; this uses Environment Agency flood and river level data from the real-time data API (Beta) |
| `de_level` | level of waterways in centimetres, Germany | Wasserstraßen- und Schifffahrtsverwaltung des Bundes, <https://www.pegelonline.wsv.de/> | Data licence Germany - Zero - 2.0 |
| `us_tide` | sea level in metres, United States | NOAA, Center for Operational Oceanographic Products and Services, <https://tidesandcurrents.noaa.gov/> | public domain |
| `gb_wind` | metered output of wind farms in MWh per half hour, Great Britain | Elexon, Insights Solution, <https://bmrs.elexon.co.uk/> | contains BMRS data © Elexon Limited copyright and database right 2026 |
| `at_humid` | relative humidity in per cent, Austria | GeoSphere Austria, Data Hub, <https://data.hub.geosphere.at/> | CC BY 4.0 |
| `us_speed` | speed of road traffic in miles per hour, New York City | NYC Department of Transportation, NYC Open Data, <https://data.cityofnewyork.us/d/i4gi-tjb9> | NYC Open Data terms of use |
| `in_pm25` | fine particles in micrograms per cubic metre, India | Central Pollution Control Board through OpenAQ, <https://openaq.org/> | CC BY 4.0 |
| `us_ozone` | ozone in parts per billion, North America | AirNow and its partner agencies, <https://www.airnow.gov/> | public; preliminary, not fully verified data |
| `se_wind` | wind speed in metres per second, Sweden | Swedish Meteorological and Hydrological Institute, <https://opendata.smhi.se/> | CC BY 4.0 |
| `us_dew` | dew point in degrees Fahrenheit, Midwest of the United States | Iowa Environmental Mesonet, Iowa State University, <https://mesonet.agron.iastate.edu/> | public domain |
| `us_wave` | wave height in metres, buoys of the United States | NOAA, National Data Buoy Center, <https://www.ndbc.noaa.gov/> | public domain |

**The laboratory** (`lab/readings.npz`). Temperature in degrees Celsius and battery voltage of 54 wireless sensors in the Intel Berkeley Research Lab, 28 February to 3 April 2004: the last
reading of every sensor in every half hour, made by `lab.py` from the log of <https://db.csail.mit.edu/labdata/labdata.html>. The page grants permission to use and reproduce the data and asks for an
acknowledgement of Peter Bodik, Wei Hong, Carlos Guestrin, Sam Madden, Mark Paskin and Romain Thibaux, who collected them. `lab/humidity.npz` holds the relative
humidity in percent, which the same sensors sent in the same messages, together with the same voltages. The two tables in
`experiments/evidence_pool/example` hold the readings of one target of this record and of its eleven input sensors.

**The snow stations** (`snow/depth.npz`, `water.npz`, `air.npz`, `stations.json`). Daily snow depth and snow water equivalent in inches and mean air temperature in degrees Fahrenheit of the 919 automatic
stations of the Snow Telemetry network, October to June of the winters 2016/17 to 2025/26, downloaded on 27 December 2026 by `snow.py` from the public service of the Natural Resources Conservation Service,
US Department of Agriculture, <https://wcc.sc.egov.usda.gov/awdbRestApi>; public domain. `value` is the value after the review of the experts, `raw` the reading as the station sent it, `check` the flag of
the automatic check and `review` the state of the review (A approved, P provisional, R raw).

**Format.** Every `.npz` file holds `V` (time, station; 32-bit floating point), `ts` (UTC) and `ids` (station numbers); the files of `v10`, `v16` and
`v17` also hold `lat` and `lon`. The `.json` file of the same name describes the origin of the file. In `v16`, `v17`, `second` and `third` it also contains the
first 16 characters of the SHA-256 digest of `V`. The scripts that made the files are `fetch_v9.py`, `fetch_v10.py`, `fetch_v16.py` and `fetch_v17.py` in
`experiments/lifted_cavity`, and `fetch_second.py`, `fetch_third.py` and `lab.py` in `experiments/evidence_pool`.

**What was changed.** The values were not altered. They were placed on a common time grid (30 minutes for rivers, one hour otherwise), and missing values
are `NaN`. When the networks were chosen, stations with readings at less than 75% of the times were left out. `second` contains the readings of the test targets
and their input sensors only; the other columns are empty. Negative values of the air-quality networks are kept here and are treated as missing when the
data are read.

The recent values are provisional and may be revised by the publishers, who are not responsible for this copy.
