"""Predict as each archived AIS observation arrives on an event-time replay clock."""
import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from downstream_analysis import forecast as model
from downstream_analysis.replay import DEFAULT_TABLE, HERE, DynamoSink, ReplayEvent, dynamo_table, run_replay


def observations(path):
    """Merge the tracks of one archive into the order of the event-time stream."""
    tracks = model.read_tracks(path)
    return sorted((time_ms, key, row) for key, track in tracks.items() for time_ms, row in track.items())


def forecast_events(reports, forest, selected):
    """A one-pass consumer of ordered reports; an issue needs only the last two positions."""
    previous = {}
    vessel_ids = {}
    pending = defaultdict(deque)
    for time_ms, key, row in reports:
        old = previous.get(key)
        if old is not None and time_ms <= old[0]:
            raise ValueError("Reports must be in strict time order within each track.")
        previous[key] = time_ms, row
        if old is None:
            continue
        before_ms, before = old
        at = datetime.fromtimestamp(time_ms / 1000, timezone.utc)
        vessel_id = vessel_ids.setdefault(key, f"T{len(vessel_ids) + 1:04d}")
        due = pending[key]
        # The current report is the first one on or after the target. A wide
        # gap or an ended capture leaves the forecast without a verified label.
        while due and due[0][0] <= time_ms:
            target_ms, origin_ms, origin, forecasts = due.popleft()
            bracket = {before_ms: before, time_ms: row}
            outcome = model.label(bracket, [before_ms, time_ms], origin, target_ms)
            if outcome is None:
                continue
            target_xy, _, method = outcome
            latitude, longitude = model.destination(origin, *target_xy)
            yield ReplayEvent(at, "verify", {
                "vessel_id": vessel_id, "observed_at": model.iso_time(origin_ms),
                "available_at": model.iso_time(time_ms), "target_latitude": latitude,
                "target_longitude": longitude, "label_method": method,
                "errors_m": {name: float(np.linalg.norm(xy - target_xy)) for name, xy in forecasts.items()},
            })
        features = model.make_features(before, row, (time_ms - before_ms) / 1000)
        if features is None:
            continue
        forecasts = {name: xy[0] for name, xy in model.forecast_offsets([features], forest).items()}
        target_ms = time_ms + 1000 * model.HORIZON_S
        predictions = {}
        for name, xy in forecasts.items():
            latitude, longitude = model.destination(row, *xy)
            predictions[name] = {"latitude": latitude, "longitude": longitude}
        due.append((target_ms, time_ms, row, forecasts))
        yield ReplayEvent(at, "issue", {
            "vessel_id": vessel_id, "observed_at": model.iso_time(time_ms),
            "target_at": model.iso_time(target_ms), "latitude": row["latitude"],
            "longitude": row["longitude"], "sog": row["sog"], "cog": row["cog"],
            "selected_model": selected, "predictions": predictions,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="One collector AIS JSONL session")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--dynamodb", action="store_true", help="Publish issues and verifications to DynamoDB")
    parser.add_argument("--table-name", default=DEFAULT_TABLE)
    parser.add_argument("--create-table", action="store_true")
    parser.add_argument("--endpoint-url", help="e.g. http://localhost:8000 for DynamoDB Local")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--run-id", default=uuid4().hex[:12])
    parser.add_argument("--speed", type=float, default=0, help="Event seconds per real second; 0 = instant")
    args = parser.parse_args()
    if args.speed < 0:
        parser.error("Replay speed must be nonnegative.")
    reports = observations(args.raw)
    if not reports:
        parser.error("The archive contains no supported, valid AIS position reports.")
    prepared = pd.read_parquet(args.results_dir / "prepared.parquet")
    forest = model.fit_forest(prepared.loc[prepared["split"] == "train"])
    selected = json.loads((args.results_dir / "metrics.json").read_text())["selected_model"]
    sink = None
    if args.dynamodb:
        table = dynamo_table(args.table_name, args.region, args.endpoint_url, args.create_table)
        sink = DynamoSink(table, args.run_id, source=f"Observation replay: {args.raw.name}")
        sink.start()
        print(f"DynamoDB run ID: {args.run_id}", flush=True)
    counts = Counter()

    class CountAndPublish:
        def write(self, event):
            if sink is not None:
                sink.write(event)
            counts[event.kind] += 1

    run_replay(forecast_events(reports, forest, selected), CountAndPublish(), args.speed)
    print(f"{len(reports)} valid positions; {counts['issue']} forecasts issued; "
          f"{counts['verify']} verified by subsequent observations.")


if __name__ == "__main__":
    main()
