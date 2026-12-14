# Dataset card

## Identity and provenance

- Dataset name: Houston, Texas Daily Weather Dataset
- Source owner: Open Meteo Historical Weather API
- Retrieval method and date: Downloaded as CSV using HTTPS request from the open meteo archive
- License or access agreement: CC BY 4.0
- Immutable version, checksum, or query: Reproducible with the same open meteo archive search parameters

## Observation and sampling

- What does one row represent: One day at set coordinates in Houston, Texas
- What population or process produced the rows: Daily aggregates weather variables 
- Which units repeat, interact, or depend on one another: Calendar days repeat with similar variables and long term patterns
- Which time, site, batch, subject, or spatial boundaries matter: Time range for the data set is 01/01/2020 through 12/31/2024 in central time at the exact coordinates `29.7604, -95.3698`

## Schema and measurement

- Identifier: Day-time column
- Features, Unit, Availability:
    - weather_code: a daily weather interpretation code
    - temperature_2m_max: daily temp max at 2m height
    - temperature_2m_min: daily temp min at 2m height
    - temperature_2m_mean: daily mean temp at 2m height
    - apparent_temperature_mean: daily apparent temp
    - precipitation_sum: daily total precipitation
    - rain_sum: daily total rainfall
    - windspeed_10m_max: max sustained windspeed at 10m height
    - wind_gusts_10m_max: max wind gust speed at 10m height
    - shortwave_radiation_sum: sum of daily shortwave solar radiation
Missing values: check for empty or invalid cells and handle those entries as needed
Target: define exact target columns for each task
Leakage risks: possible leakage risk from ill defined column cutoff boundaries


## Data access and privacy

Commit: all documentation, configuration, algorithms, and fixtures
Local: the dataset and original archive query
No credentials are required and fixtures are obtained using small sample CSVs that are easy to load

## Representativeness and limitations

Exclusions: sub-daily/hourly data, comparisons across houston, dates outside the range of the dataset sample
Selection effects: dataset only represents the exact coordinates and given time window
Label limitations: certain thresholded targets may have arbitrary cutoffs
Measurement changes: subtle shifts could result from changes in model updates 
Irrelevant populations: not representative of street level or hyper specific locations