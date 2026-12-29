# Data

The raw records are not copied here. The first two scripts download them into `data/raw/`.

| Data | Source | Script |
| --- | --- | --- |
| Flight records, January to December 2024 | US Bureau of Transportation Statistics, Reporting Carrier On-Time Performance, https://www.transtats.bts.gov | `code/01_download_flights.py` |
| Hourly airport weather (METAR), 49 airports, 2024 | Iowa Environmental Mesonet, Iowa State University, https://mesonet.agron.iastate.edu/request/download.phtml | `code/02_download_weather.py` |

`results/flight_audit.parquet` holds the flights of November and December 2024 used in the test. Its schedule and delay fields derive from the BTS records, and the forecasts are outputs of the models in this repository.
