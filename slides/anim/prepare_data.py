"""Small JSON of the bike data for the tasks animation. Run from the repo root."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "bikes.json"


def paris(index):
    """UTC timestamps of the data to Paris wall-clock time."""
    return index.tz_localize("UTC").tz_convert("Europe/Paris").tz_localize(None)


seb = pd.read_parquet("data/sebastopol.parquet")
y = seb.groupby("date")["bike_count"].sum(min_count=1).asfreq("h").interpolate(limit=3)
y.index = paris(y.index)
weather = pd.read_parquet("data/paris-weather.parquet").set_index("date")[["precipitation", "wind_speed"]]
weather.index = paris(weather.index)

# The week of the 18 September 2025 transport strike, its weather, and the days after it to forecast
week = y["2025-09-15":"2025-09-21"]
future = y["2025-09-22":"2025-09-24"]
# The covariates are known over the forecast window too
week_weather = weather["2025-09-15":"2025-09-23 23:00"]

# Act 1: the counter at four time scales, then its change points through the pandemic, day by day
year = y["2025"].resample("D").sum(min_count=1)
years = y["2020-02-17":"2025-12-28"].resample("W").sum(min_count=1)
covid = y["2020-02-17":"2021-06-30"].resample("D").sum(min_count=1)
changes = {"2020-03-17": "lockdown", "2020-05-11": "reopening", "2020-10-30": "2nd lockdown", "2020-12-15": "curfew",
           "2021-05-19": "terraces open"}


def frac(dates, start, stop):
    """Position of dates along an axis from start to stop, in [0, 1]."""
    return np.round((pd.DatetimeIndex(dates) - start) / (stop - start), 4).tolist()


year_axis, years_axis = (year.index[0], year.index[-1]), (years.index[0], years.index[-1])
month_starts = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
year_starts = pd.date_range("2021-01-01", "2025-01-01", freq="YS")
christmas = [int(years.index.searchsorted(pd.Timestamp(f"{a}-12-25"))) for a in range(2020, 2025)]

counters = pd.read_parquet("data/bike-counters-2025.parquet")
counters["date"] = paris(pd.DatetimeIndex(counters["date"]))
sites = counters.groupby("counter_name", observed=True)[["latitude", "longitude"]].first()
# One weekday of every counter, scaled by its own maximum, to pulse the map
day = counters[counters.date.between("2025-09-16", "2025-09-16 23:00")]
profiles = day.pivot_table(index="counter_name", columns="date", values="bike_count", observed=True)
profiles = profiles.div(profiles.max(axis=1), axis=0).fillna(0).reindex(sites.index).fillna(0)

data = {
    "week": week.tolist(),
    "future": future.tolist(),
    "rain": week_weather.precipitation.round(1).tolist(),
    "wind": week_weather.wind_speed.round(1).tolist(),
    "year": year.round().tolist(),
    "years": years.round().tolist(),
    "covid": covid.round().tolist(),
    "covid_span": frac([covid.index[0], covid.index[-1]], *years_axis),
    "covid_ticks": [frac(quarters := pd.date_range("2020-04-01", "2021-04-01", freq="QS"), covid.index[0], covid.index[-1]),
                    quarters.strftime("%b %Y").tolist()],
    "changes": [frac(list(changes), covid.index[0], covid.index[-1]), list(changes.values())],
    "year_ticks": [frac(month_starts, *year_axis), month_starts.strftime("%b").tolist()],
    "years_ticks": [frac(year_starts, *years_axis), year_starts.strftime("%Y").tolist()],
    # Where each window sits inside the next, wider one: the day, the week, the year
    "spans": [[24 / 167, 47 / 167], frac([week.index[0], week.index[-1]], *year_axis),
              frac(["2025-01-01", years.index[-1]], *years_axis)],
    "lockdown": frac(["2020-03-17", "2020-05-11"], *years_axis),
    "christmas": christmas,
    "sites": {
        "lat": sites.latitude.round(5).tolist(),
        "lon": sites.longitude.round(5).tolist(),
        "profile": np.round(profiles.to_numpy(), 3).tolist(),
    },
}
OUT.write_text(json.dumps(data))
print(f"{len(week)} hours, {len(week_weather)} weather hours, {len(sites)} sites -> {OUT}")
