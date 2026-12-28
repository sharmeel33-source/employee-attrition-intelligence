"""Fit and score the models once, offline, and save what the app shows.

Run after `python -m fedquits.build`:  python -m fedquits.fit   (about two minutes, 900 MB of
memory, which is why the app does not do it)
"""
from __future__ import annotations

import json

import pandas as pd

from . import config, model

PLAIN = ["chosen", "difference", "beats_baseline", "dispersion", "range_coverage"]


def save(result: dict) -> None:
    keep = ["employees", "quits", result["chosen"]["model"]]
    rows = result["rows"].groupby(list(config.DIMENSIONS))[keep].sum().reset_index()
    rows.astype({c: "category" for c in config.DIMENSIONS}).to_parquet(
        config.ROWS_PATH, index=False, compression="zstd")
    out = {name: result[name] for name in PLAIN}
    out["test"] = result["test"].reset_index().to_dict("records")
    out["validation"] = result["validation"].to_dict("records")
    out["groups"] = result["groups"].round(4).to_dict("list")
    out["periods"] = result["periods"].astype(float).to_dict("list")
    config.RESULTS_PATH.write_text(json.dumps(out), encoding="utf-8")


def load() -> dict:
    saved = json.loads(config.RESULTS_PATH.read_text(encoding="utf-8"))
    rows = pd.read_parquet(config.ROWS_PATH)
    for column in config.DIMENSIONS:
        rows[column] = rows[column].astype(str)
    return {**saved, "rows": rows,
            "test": pd.DataFrame(saved["test"]).set_index("method"),
            "validation": pd.DataFrame(saved["validation"]),
            "groups": pd.DataFrame(saved["groups"]),
            "periods": pd.DataFrame(saved["periods"])}


def main() -> None:
    result = model.evaluate(model.load_cells())
    save(result)
    print(result["test"].round(4).to_string())
    print("chosen", result["chosen"], "| clearly beats baseline:", result["beats_baseline"],
          "| difference", [round(v, 3) for v in result["difference"]],
          "| range held for", f"{result['range_coverage']:.0%}")


if __name__ == "__main__":
    main()
