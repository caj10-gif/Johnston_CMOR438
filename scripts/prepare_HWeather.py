'''Ensure data/local/houston_weather_daily.csv exists for local runs and CI.'''

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "data" / "local" / "houston_weather_daily.csv"

OPEN_METEO_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude=29.7604&longitude=-95.3698"
    "&start_date=2020-01-01&end_date=2024-12-31"
    "&daily=weather_code,temperature_2m_max,temperature_2m_min,"
    "temperature_2m_mean,apparent_temperature_mean,precipitation_sum,"
    "rain_sum,wind_speed_10m_max,wind_gusts_10m_max,shortwave_radiation_sum"
    "&timezone=America%2FChicago"
)
# inconvenient column naming 
COLUMN_RENAME_MAP = {
    "weather_code": "weather_code (wmo code)",
    "temperature_2m_max": "temperature_2m_max (°C)",
    "temperature_2m_min": "temperature_2m_min (°C)",
    "temperature_2m_mean": "temperature_2m_mean (°C)",
    "apparent_temperature_mean": "apparent_temperature_mean (°C)",
    "precipitation_sum": "precipitation_sum (mm)",
    "rain_sum": "rain_sum (mm)",
    "wind_speed_10m_max": "wind_speed_10m_max (km/h)",
    "wind_gusts_10m_max": "wind_gusts_10m_max (km/h)",
    "shortwave_radiation_sum": "shortwave_radiation_sum (MJ/m²)",
}
EXPECTED_COLUMNS = [
    "time",
    "weather_code (wmo code)",
    "temperature_2m_max (°C)",
    "temperature_2m_min (°C)",
    "temperature_2m_mean (°C)",
    "apparent_temperature_mean (°C)",
    "precipitation_sum (mm)",
    "rain_sum (mm)",
    "wind_speed_10m_max (km/h)",
    "wind_gusts_10m_max (km/h)",
    "shortwave_radiation_sum (MJ/m²)",
]

def fetch_open_meteo_csv() -> pd.DataFrame:
    with urlopen(OPEN_METEO_URL, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    daily = payload["daily"]
    df = pd.DataFrame(daily).rename(columns=COLUMN_RENAME_MAP)
    return df[EXPECTED_COLUMNS]

def build_fallback_df() -> pd.DataFrame:
    rng = np.random.default_rng(438)
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    n = len(dates)
    day_of_year = dates.dayofyear.to_numpy()
    seasonal = np.sin(2.0 * np.pi * (day_of_year - 110) / 365.25)

    temp_max = 26.0 + 8.5 * seasonal + rng.normal(0.0, 2.5, size=n)
    temp_min = temp_max - rng.uniform(7.0, 12.0, size=n)
    temp_mean = 0.5 * (temp_max + temp_min)
    apparent_mean = temp_mean + 1.5 * seasonal + rng.normal(0.0, 1.0, size=n)
    rain_flag = rng.random(n) < 0.28
    rain_sum = np.where(rain_flag, rng.gamma(shape=1.5, scale=8.0, size=n), 0.0)
    weather_code = np.where(rain_sum > 5.0, 63, np.where(rain_sum > 0.0, 61, 1))
    wind_max = rng.uniform(10.0, 32.0, size=n) + 0.3 * rain_sum
    wind_gusts = wind_max * rng.uniform(1.3, 1.7, size=n)
    radiation = np.clip(
        18.0 + 6.0 * seasonal - 0.35 * rain_sum + rng.normal(0.0, 2.0, size=n),
        2.0,
        30.0,
    )
    return pd.DataFrame(
        {
            "time": dates.strftime("%Y-%m-%d"),
            "weather_code (wmo code)": weather_code.astype(int),
            "temperature_2m_max (°C)": np.round(temp_max, 2),
            "temperature_2m_min (°C)": np.round(temp_min, 2),
            "temperature_2m_mean (°C)": np.round(temp_mean, 2),
            "apparent_temperature_mean (°C)": np.round(apparent_mean, 2),
            "precipitation_sum (mm)": np.round(rain_sum, 2),
            "rain_sum (mm)": np.round(rain_sum, 2),
            "wind_speed_10m_max (km/h)": np.round(wind_max, 2),
            "wind_gusts_10m_max (km/h)": np.round(wind_gusts, 2),
            "shortwave_radiation_sum (MJ/m²)": np.round(radiation, 2),
        }
    )[EXPECTED_COLUMNS]

def main() -> None:
    if OUTPUT_PATH.exists():
        print(f"Dataset already present at {OUTPUT_PATH}")
        return
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        df = fetch_open_meteo_csv()
        source = "Open-Meteo archive"
    except (URLError, TimeoutError, KeyError, ValueError):
        df = build_fallback_df()
        source = "deterministic synthetic fallback"
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH} ({source})")

if __name__ == "__main__":
    main()