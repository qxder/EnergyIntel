"""Load a verified audit inventory and query the official Parquet files."""

import json

import duckdb
import pandas as pd

from energyintel.data import read_config


def run_queries(root, audit_path, sql_dir, output):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    indexed = pd.DataFrame([{key: row[key] for key in ("path", "source", "event", "well", "rows")}
                            for row in audit["instances"]])
    indexed["filename"] = indexed["path"].map(lambda name: (root / name).resolve().as_posix())
    events, phases, _ = read_config(root)
    labels = pd.DataFrame(list(phases.items()), columns=["code", "phase"])
    event_names = pd.DataFrame(list(events.items()), columns=["event", "event_name"])
    output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"temp_directory": str(root / ".duckdb-tmp")}) as connection:
        connection.register("instances", indexed)
        connection.register("label_map", labels)
        connection.register("event_names", event_names)
        connection.read_parquet(indexed["filename"].tolist(), filename=True).create_view("observations")
        for path in sorted(sql_dir.glob("0[1-5]_*.sql")):
            sql = path.read_text(encoding="utf-8")
            frame = connection.execute(sql).fetchdf()
            frame.to_csv(output / (path.stem + ".csv"), index=False)
    return audit["scope"]
