"""Seal a forecast of one day before its counts are published, for the session to open and score.

Run from the repository root, before the day is published: PYTHONPATH=. python tools/seal_forecast.py 2026-12-08
Writes data/sealed-forecast.parquet: the t0 quantiles of each hour of that day (UTC index), and the last hour it saw.
Commit the file: the commit date shows that the forecast was made before the counts were known.
"""
import sys

import pandas as pd

import tsfm_utils as tu

COUNTER = "Totem 73 boulevard de Sébastopol S-N"

day = pd.Timestamp(sys.argv[1])
start = day.tz_localize("Europe/Paris").tz_convert("UTC").tz_localize(None)
end = start + pd.Timedelta(hours=24)
live = tu.load_live_counts(COUNTER).interpolate(limit=6)
last = live.index[-1]
if last >= start:
    sys.exit(f"{day:%Y-%m-%d} is already published (counts until {last} UTC): the forecast would not be sealed")
horizon = int((end - last) / pd.Timedelta(hours=1))
quantiles = tu.T0().predict(live.to_numpy()[None, -2048:], horizon)[0]
index = pd.date_range(last + pd.Timedelta(hours=1), periods=horizon, freq="h", name="date")
sealed = pd.DataFrame(quantiles, index=index, columns=[f"q{level:g}" for level in tu.QUANTILES]).loc[start:end - pd.Timedelta(hours=1)]
sealed["data until"] = last
sealed.to_parquet("data/sealed-forecast.parquet")
print(f"sealed {len(sealed)} hours of {day:%A %d %B}, from counts until {last} UTC, {horizon} hours ahead")
