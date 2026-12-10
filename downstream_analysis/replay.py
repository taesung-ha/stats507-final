"""Replay issued forecasts and subsequent AIS verification in event-time order."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from uuid import uuid4


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "predictions.jsonl"
DEMO = HERE / "demo" / "predictions.ndjson"
DEFAULT_TABLE = "vessel-forecast-replay"


def default_file():
    return RESULTS if RESULTS.is_file() else DEMO


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"UTC offset required in timestamp {value!r}")
    return dt.astimezone(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class ReplayEvent:
    at: datetime
    kind: str
    payload: dict


def read_predictions(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def issue_payload(row):
    issued = {field: row[field] for field in
              ("vessel_id", "observed_at", "target_at", "latitude", "longitude",
               "sog", "cog", "selected_model")}
    issued["predictions"] = {
        name: {"latitude": point["latitude"], "longitude": point["longitude"]}
        for name, point in row["predictions"].items()
    }
    return issued


def verification_payload(row):
    verified = {field: row[field] for field in
                ("vessel_id", "observed_at", "available_at", "target_latitude",
                 "target_longitude", "label_method")}
    verified["errors_m"] = {name: point["error_m"] for name, point in row["predictions"].items()}
    return verified


def replay_events(rows):
    events = []
    for row in rows:
        observed = timestamp(row["observed_at"])
        target = timestamp(row["target_at"])
        available = timestamp(row["available_at"])
        if not observed < target <= available:
            raise ValueError("A forecast must precede its target and verification.")
        events.append(ReplayEvent(observed, "issue", issue_payload(row)))
        events.append(ReplayEvent(available, "verify", verification_payload(row)))
    return sorted(events, key=lambda event: (event.at, event.kind != "issue"))


def run_replay(events, sink, speed):
    if speed < 0:
        raise ValueError("Replay speed must be nonnegative.")
    start_wall = time.monotonic()
    first_at = None
    for event in events:
        if first_at is None:
            first_at = event.at
        if speed:
            due = start_wall + (event.at - first_at).total_seconds() / speed
            time.sleep(max(0, due - time.monotonic()))
        sink.write(event)


def dynamo_table(name, region, endpoint=None, create=False):
    import boto3
    from botocore.exceptions import ClientError

    options = {"region_name": region}
    if endpoint:
        options["endpoint_url"] = endpoint
        if urlparse(endpoint).hostname in {"127.0.0.1", "localhost", "::1"}:
            options.update(aws_access_key_id="local", aws_secret_access_key="local")
    resource = boto3.resource("dynamodb", **options)
    if create:
        try:
            table = resource.create_table(
                TableName=name,
                KeySchema=[{"AttributeName": "track_id", "KeyType": "HASH"},
                           {"AttributeName": "observed_at", "KeyType": "RANGE"}],
                AttributeDefinitions=[{"AttributeName": key, "AttributeType": "S"}
                                      for key in ("track_id", "observed_at")],
                BillingMode="PAY_PER_REQUEST",
            )
            table.wait_until_exists()
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ResourceInUseException":
                raise
    return resource.Table(name)


def decimal_item(item):
    return json.loads(json.dumps(item, allow_nan=False), parse_float=Decimal)


def query_track(table, track_id):
    from boto3.dynamodb.conditions import Key

    args = {"KeyConditionExpression": Key("track_id").eq(track_id), "ConsistentRead": True}
    items = []
    while True:
        page = table.query(**args)
        items.extend(page["Items"])
        if "LastEvaluatedKey" not in page:
            return items
        args["ExclusiveStartKey"] = page["LastEvaluatedKey"]


class DynamoSink:
    """Each run owns independent vessel partitions so prior labels cannot leak in."""

    def __init__(self, table, run_id, source="AIS replay"):
        if not run_id or "#" in run_id:
            raise ValueError("Supply a nonempty run ID without '#'.")
        self.table = table
        self.run_id = run_id
        self.source = source
        self.seen = set()

    def start(self):
        self.table.put_item(
            Item={"track_id": f"{self.run_id}#manifest", "observed_at": "run", "source": self.source},
            ConditionExpression="attribute_not_exists(track_id)",
        )

    def write(self, event):
        row = event.payload
        vessel = row["vessel_id"]
        key = {"track_id": f"{self.run_id}#vessel#{vessel}",
               "observed_at": iso(timestamp(row["observed_at"]))}
        if event.kind == "issue":
            # Retrying this write preserves any verification that has already arrived.
            self.table.update_item(
                Key=key, UpdateExpression="SET issued = :issued",
                ExpressionAttributeValues={":issued": decimal_item(issue_payload(row))},
            )
            if vessel not in self.seen:
                self.table.put_item(Item={"track_id": f"{self.run_id}#catalog", "observed_at": vessel})
                self.seen.add(vessel)
        elif event.kind == "verify":
            fields = ("available_at", "target_latitude", "target_longitude", "label_method", "errors_m")
            verification = {field: row[field] for field in fields}
            self.table.update_item(
                Key=key, UpdateExpression="SET verification = :truth",
                ExpressionAttributeValues={":truth": decimal_item(verification)},
                ConditionExpression="attribute_exists(track_id)",
            )
        else:
            raise ValueError(f"Unknown event kind {event.kind!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_file())
    parser.add_argument("--table-name", default=DEFAULT_TABLE)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--endpoint-url", help="DynamoDB Local endpoint, e.g. http://localhost:8000")
    parser.add_argument("--create-table", action="store_true")
    parser.add_argument("--run-id", default=uuid4().hex[:12], help="Fresh identifier per playback")
    parser.add_argument("--speed", type=float, default=120, help="Event-time seconds per wall second; 0 = instant")
    args = parser.parse_args()
    if args.speed < 0:
        parser.error("--speed must be nonnegative")
    events = replay_events(read_predictions(args.input))
    if not events:
        parser.error("Input contains no forecasts.")
    table = dynamo_table(args.table_name, args.region, args.endpoint_url, args.create_table)
    source = "Synthetic demo" if args.input.resolve() == DEMO else args.input.name
    sink = DynamoSink(table, args.run_id, source)
    sink.start()
    print(f"Run ID: {args.run_id} | table: {args.table_name} | {len(events)//2} forecasts", flush=True)
    run_replay(events, sink, args.speed)
    print("Replay complete.")


if __name__ == "__main__":
    main()
