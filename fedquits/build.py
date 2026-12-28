"""Download the OPM files that are needed and reduce them to counts for groups.

Run: python -m fedquits.build     (about 600 MB of downloads, kept in data/opm/raw)

The result, data/opm/cells.parquet, holds employees and quits per period and group. No
record about a person is kept.
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from datetime import date

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import config

SHARED = ["agency", "agency_code", "occupational_group", "age_bracket",
          "length_of_service_years", "duty_station_state", "count"]
SEPARATION = SHARED + ["separation_category_code", "drp_indicator",
                       "personnel_action_effective_date_yyyymm"]
EXIT_TYPES = {"SA": "Transfer to another agency", "SB": "Transfer to another agency",
              "SD": "Retirement", "SE": "Retirement", "SG": "Retirement",
              "SH": "Reduction in force", "SJ": "Termination or expired appointment",
              "SL": "Other"}


def months(first: str, last: str) -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(f"{first[:4]}-{first[4:]}",
                                                         f"{last[:4]}-{last[4:]}", freq="M")]


def add_months(month: str, count: int) -> str:
    return (pd.Period(f"{month[:4]}-{month[4:]}", freq="M") + count).strftime("%Y%m")


def _get(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "quit-rate-build"})
    return urllib.request.urlopen(request, timeout=900)


def fetch(kind: str, month: str, versions: dict):
    """The current version of one monthly file, downloaded once."""
    version = versions[month]
    path = config.RAW_DIR / f"{kind}_{month}_{version}.parquet"
    if not path.exists():
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with _get(f"{config.API}/{kind}/{month[:4]}/{month[4:]}/{version}/download") as reply, \
                open(part, "wb") as out:
            shutil.copyfileobj(reply, out)
        part.replace(path)
        print("downloaded", path.name)
    return path


def current_versions(kind: str) -> dict:
    with _get(f"{config.API}/{kind}?current=true") as reply:
        return {f["year"] + f["month"]: f["version"] for f in json.load(reply) if f["current"]}


def service_band(years: pd.Series) -> pd.Series:
    value = pd.to_numeric(years, errors="coerce")
    bands = pd.cut(value, [-np.inf, 1, 3, 5, 10, 20, np.inf], right=False,
                   labels=config.SERVICE_ORDER[:-1])
    return bands.astype(object).where(value.notna(), "Not stated")


def age_band(bracket: pd.Series) -> pd.Series:
    mapping = {"LESS THAN 20": "Under 30", "20-24": "Under 30", "25-29": "Under 30",
               "30-34": "30-39", "35-39": "30-39", "40-44": "40-49", "45-49": "40-49",
               "50-54": "50-59", "55-59": "50-59", "60-64": "60 or over",
               "65 OR MORE": "60 or over"}
    return bracket.map(mapping).fillna("Not stated")


def tidy_name(text: str) -> str:
    small = {"Of", "And", "The", "For", "On", "In"}
    words = text.strip().title().replace("'S", "'s").split()
    return " ".join(w.lower() if i and w in small else w for i, w in enumerate(words))


def grouped(frame: pd.DataFrame, keep: dict) -> pd.DataFrame:
    """OPM's columns turned into the five grouping dimensions."""
    state = frame["duty_station_state"].fillna("Not stated")
    location = state.where(state.isin(keep["location"]), "Elsewhere")
    location = location.map(tidy_name).where(state != "REDACTED", config.WITHHELD)
    return pd.DataFrame({
        "agency": frame["agency_code"].map(keep["agency"]).fillna("All other agencies"),
        "occupation": frame["occupational_group"].map(keep["occupation"]).fillna(
            "All other occupations"),
        "age": age_band(frame["age_bracket"]),
        "service": service_band(frame["length_of_service_years"]),
        "location": location,
        "n": frame["count"].astype(int),
    }, index=frame.index)


def choose_names(first_snapshot: pd.DataFrame) -> dict:
    """Which agencies, occupations and places get their own name. Decided on the earliest
    snapshot, so nothing about later periods affects it."""
    def top(column: str, size: int) -> list:
        counts = first_snapshot.groupby(column).size().sort_values(ascending=False)
        return [v for v in counts.index if v != "REDACTED"][:size]

    names = first_snapshot.drop_duplicates("agency_code").set_index("agency_code")["agency"]
    return {
        "agency": {code: tidy_name(names[code]) for code in top("agency_code", config.TOP_AGENCIES)},
        "occupation": {g: tidy_name(g).removesuffix(" Group")
                       for g in top("occupational_group", config.TOP_OCCUPATIONS)},
        "location": set(top("duty_station_state", config.TOP_LOCATIONS)),
    }


def quits_only(separations: pd.DataFrame) -> pd.Series:
    """The target: resignations that were not part of the deferred resignation program."""
    return ((separations["separation_category_code"] == config.QUIT_CODE)
            & (separations["drp_indicator"] != "Y"))


def exit_type(separations: pd.DataFrame) -> pd.Series:
    """Why an exit is or is not counted, for the record of what was left out."""
    other = separations["separation_category_code"].map(EXIT_TYPES).fillna("Other")
    other = other.mask(separations["drp_indicator"] == "Y", "Deferred resignation program")
    return other.mask(quits_only(separations), "Voluntary quit (counted)")


def cells_for(period: tuple, snapshots: dict, separations: pd.DataFrame, keep: dict):
    """One period: (rows of employees and quits per group, exits by type)."""
    name, first, last, before, end = period
    keys = list(config.DIMENSIONS)
    start = grouped(snapshots[before], keep).groupby(keys)["n"].sum()
    finish = grouped(snapshots[end], keep).groupby(keys)["n"].sum()
    inside = separations[separations["personnel_action_effective_date_yyyymm"].between(first, last)
                         & (separations["file_month"] <= add_months(last, config.LAG_MONTHS))]
    quits = grouped(inside[quits_only(inside)], keep).groupby(keys)["n"].sum()
    table = pd.concat({"start": start, "end": finish, "quits": quits}, axis=1).fillna(0)
    table["employees"] = (table["start"] + table["end"]) / 2
    table = table.reset_index()
    table.insert(0, "period", config.NAMES.index(name))
    exits = inside.groupby(exit_type(inside))["count"].apply(lambda c: int(c.astype(int).sum()))
    return table[["period", *keys, "start", "employees", "quits"]], exits.to_dict()


def read(path, columns) -> pd.DataFrame:
    return pq.read_table(path, columns=columns).to_pandas()


def main() -> None:
    employment, separation = current_versions("employment"), current_versions("separations")
    wanted = sorted({p[3] for p in config.PERIODS} | {p[4] for p in config.PERIODS})
    separation_months = months(config.PERIODS[0][1],
                               add_months(config.PERIODS[-1][2], config.LAG_MONTHS))
    snapshots = {}
    for month in wanted:
        snapshots[month] = read(fetch("employment", month, employment), SHARED)
        print("read employment", month, len(snapshots[month]))
    frames = []
    for month in separation_months:
        frame = read(fetch("separations", month, separation), SEPARATION)
        frame["file_month"] = month
        frames.append(frame)
    separations = pd.concat(frames, ignore_index=True)

    keep = choose_names(snapshots[wanted[0]])
    tables, excluded = [], {}
    for period in config.PERIODS:
        table, exits = cells_for(period, snapshots, separations, keep)
        tables.append(table)
        excluded[period[0]] = exits
    cells = pd.concat(tables, ignore_index=True)
    # A quit in a group with nobody at either snapshot has no rate; count how many there are.
    lost = cells[cells["employees"] == 0]["quits"].sum()
    total = cells["quits"].sum()
    cells = cells[cells["employees"] > 0].reset_index(drop=True)
    for column in config.DIMENSIONS:
        cells[column] = cells[column].astype("category")
    cells = cells.astype({"period": "int8", "start": "float32", "employees": "float32",
                          "quits": "float32"})
    config.CELLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(config.CELLS_PATH, index=False, compression="zstd")
    meta = {
        "source": config.CREDIT, "downloaded": date.today().isoformat(),
        "employment_files": {m: employment[m] for m in wanted},
        "separation_files": {m: separation[m] for m in separation_months},
        "headcount": {m: int(len(s)) for m, s in snapshots.items()},
        "exits": excluded, "quits_without_a_group_headcount": int(lost),
        "quits_total": int(total), "cells": int(len(cells)),
    }
    config.META_PATH.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(cells):,} rows, {config.CELLS_PATH.stat().st_size / 1e6:.1f} MB; "
          f"{lost:,.0f} of {total:,.0f} quits had no headcount")


if __name__ == "__main__":
    main()
