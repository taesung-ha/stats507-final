"""Train and evaluate five-minute position forecasts for archived AIS sessions.

From the repository root, run python -m downstream_analysis.forecast --help.
All geometry uses the local east/north tangent approximation at the origin.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from math import cos, degrees, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from processors.normalize_ais import normalize_ais_record

HORIZON_S = 300
MAX_HISTORY_GAP_S = 120
MAX_BRACKET_S = 60
EARTH_RADIUS_M = 6371008.8
KNOT_MPS = 1852 / 3600
MOVING_KN = 1.0
FEATURE_COLUMNS = ["east_mps", "north_mps", "prior_east_mps", "prior_north_mps", "sog", "elapsed_s"]
MODEL_NAMES = ("last_position", "constant_velocity", "random_forest")
SPLITS = ("train", "validation", "test")
TARGET_COLUMNS = ["target_east_m", "target_north_m"]


def offset(origin, point):
    """Return local east/north displacement in metres, wrapping the date line."""
    dlon = (point["longitude"] - origin["longitude"] + 180) % 360 - 180
    return EARTH_RADIUS_M * np.array([
        cos(radians(origin["latitude"])) * radians(dlon),
        radians(point["latitude"] - origin["latitude"]),
    ])


def destination(origin, east_m, north_m):
    """Invert the local projection at the observed origin, returning (lat, lon)."""
    lat = origin["latitude"] + degrees(north_m / EARTH_RADIUS_M)
    lon = origin["longitude"] + degrees(east_m / (EARTH_RADIUS_M * cos(radians(origin["latitude"]))))
    return float(lat), float((lon + 180) % 360 - 180)


def make_features(previous, current, elapsed_s):
    """Compute inference inputs from two validated, time-ordered reports."""
    speed, course = current["sog"], current["cog"]
    if speed is None or not 0 <= speed < 102.2 or course is None or not 0 <= course < 360:
        return None
    if not 0 < elapsed_s <= MAX_HISTORY_GAP_S or abs(current["latitude"]) >= 89.9:
        return None
    angle = radians(course)
    prior_velocity = -offset(current, previous) / elapsed_s
    return [speed * KNOT_MPS * sin(angle), speed * KNOT_MPS * cos(angle),
            *prior_velocity, speed, elapsed_s]


def iso_time(time_ms):
    utc = datetime.fromtimestamp(time_ms / 1000, tz=timezone.utc)
    return utc.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def pseudonym(lookup, mmsi):
    """Assign an opaque, local sequential identifier within a single shared lookup."""
    if mmsi not in lookup:
        lookup[mmsi] = f"V{len(lookup) + 1:04d}"
    return lookup[mmsi]


def split_for_date(date):
    if "20260901" <= date < "20261101":
        return "train"
    if "20261101" <= date < "20261201":
        return "validation"
    if date == "20261201":
        return "test"
    return None


def read_tracks(path):
    """Keep the first valid report for each (file, connection, MMSI, event ms)."""
    tracks = defaultdict(dict)
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                row = normalize_ais_record(json.loads(line))
            except ValueError:
                continue
            if row is not None:
                time_ms = int(datetime.fromisoformat(row["event_time"].replace("Z", "+00:00")).timestamp() * 1000)
                tracks[row["connection_id"], row["mmsi"]].setdefault(time_ms, row)
    return tracks


def label(track, times, current, target_ms):
    """Return displacement, label release time, and source of the 5-min target."""
    j = bisect_left(times, target_ms)
    if j == len(times):
        return None
    after = times[j]
    if after == target_ms:
        return offset(current, track[after]), after, "exact"
    if j == 0:
        return None
    before = times[j - 1]
    if max(target_ms - before, after - target_ms) > MAX_BRACKET_S * 1000:
        return None
    weight = (target_ms - before) / (after - before)
    xy = (1 - weight) * offset(current, track[before]) + weight * offset(current, track[after])
    return xy, after, "interpolated"


def prepare(raw_dir):
    """Build scored anchors file by file and keep geographic metadata local."""
    prepared, locations = [], []
    vessel_ids = {}
    candidates = Counter()
    files = Counter()
    paths = sorted(Path(raw_dir).glob("ais_*.jsonl"))
    if not paths:
        raise ValueError(f"No AIS session files (ais_*.jsonl) found in {raw_dir}")
    for file_index, path in enumerate(paths):
        split = split_for_date(path.name.split("_")[1][:8])
        if split is None:
            continue
        files[split] += 1
        for (_, mmsi), track in read_tracks(path).items():
            times = sorted(track)
            for previous, now in zip(times, times[1:]):
                row = track[now]
                if split_for_date(row["event_time"][:10].replace("-", "")) != split:
                    continue
                features = make_features(track[previous], row, (now - previous) / 1000)
                if features is None:
                    continue
                candidates[split] += 1
                target = now + HORIZON_S * 1000
                outcome = label(track, times, row, target)
                if outcome is None:
                    continue
                xy, available, method = outcome
                # Prevent anchors crossing a split boundary from leaking labels.
                if split_for_date(track[available]["event_time"][:10].replace("-", "")) != split:
                    continue
                vessel_id = pseudonym(vessel_ids, mmsi)
                prepared.append({
                    "split": split, "session": file_index, "vessel_id": vessel_id,
                    "label_method": method, **dict(zip(FEATURE_COLUMNS, features)),
                    **dict(zip(TARGET_COLUMNS, xy)),
                })
                if split == "test":
                    target_lat, target_lon = destination(row, *xy)
                    locations.append({
                        "vessel_id": vessel_id, "observed_at": iso_time(now),
                        "target_at": iso_time(target), "available_at": iso_time(available),
                        "latitude": row["latitude"], "longitude": row["longitude"],
                        "sog": row["sog"], "cog": row["cog"], "label_method": method,
                        "target_latitude": target_lat, "target_longitude": target_lon,
                    })
    frame = pd.DataFrame(prepared)
    if frame.empty:
        raise ValueError("No scored anchors in the supported train/validation/test session dates.")
    # Pandas persists attrs in Parquet metadata. Public samples omit absolute
    # locations, timestamps, names and MMSIs while retaining grouping and counts.
    frame.attrs["candidate_counts"] = dict(candidates)
    frame.attrs["raw_file_counts"] = dict(files)
    return frame, locations


def split_frames(frame, backend):
    if set(frame["split"]) != set(SPLITS):
        raise ValueError("The experiment requires eligible anchors in each of train, validation, and test.")
    if backend == "python":
        return {name: frame[frame["split"] == name] for name in SPLITS}
    if backend != "huggingface":
        raise ValueError(f"Unknown dataset backend: {backend}")
    from datasets import Dataset, DatasetDict
    dataset = Dataset.from_pandas(frame, preserve_index=False)
    parts = DatasetDict({name: dataset.filter(lambda row: row["split"] == name,
                                              desc=f"Prepare {name} split") for name in SPLITS})
    return {name: partition.to_pandas() for name, partition in parts.items()}


def fit_forest(train):
    """Fit a deterministic correction in metres to the constant-velocity forecast."""
    x = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    truth = train[TARGET_COLUMNS].to_numpy(dtype=float)
    forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=507, n_jobs=1)
    return forest.fit(x, truth - HORIZON_S * x[:, :2])


def forecast_offsets(features, forest):
    """Predict N displacement vectors per model from a (N, 6) array."""
    x = np.asarray(features, dtype=float)
    straight = HORIZON_S * x[:, :2]
    return {"last_position": np.zeros_like(straight), "constant_velocity": straight,
            "random_forest": straight + forest.predict(x)}


def score(frame, forest):
    forecasts = forecast_offsets(frame[FEATURE_COLUMNS].to_numpy(dtype=float), forest)
    truth = frame[TARGET_COLUMNS].to_numpy(dtype=float)
    errors = {name: np.linalg.norm(points - truth, axis=1) for name, points in forecasts.items()}
    moving = frame["sog"].to_numpy() >= MOVING_KN
    summary = {}
    for group, mask in (("all", np.ones(len(frame), dtype=bool)), ("moving", moving), ("low_speed", ~moving)):
        summary[group] = {}
        for name, values in errors.items():
            subset = values[mask]
            median, p90 = np.quantile(subset, [0.5, 0.9]) if len(subset) else (None, None)
            summary[group][name] = {"n": len(subset), "median_m": median, "p90_m": p90}
    return forecasts, errors, summary


def evaluate(frame, backend):
    parts = split_frames(frame, backend)
    forest = fit_forest(parts["train"])
    _, _, validation = score(parts["validation"], forest)
    if not validation["moving"]["last_position"]["n"]:
        raise ValueError("Validation needs moving anchors for model selection.")
    selected = min(MODEL_NAMES, key=lambda model: validation["moving"][model]["median_m"])
    forecasts, errors, test = score(parts["test"], forest)
    counts = {}
    for name, data in parts.items():
        counts[name] = {
            "samples": len(data), "vessels": int(data["vessel_id"].nunique()),
            "eligible_sessions": int(data["session"].nunique()),
            "raw_files": frame.attrs["raw_file_counts"][name],
            "candidate_anchors": frame.attrs["candidate_counts"][name],
            "moving": int((data["sog"] >= MOVING_KN).sum()),
            "exact": int((data["label_method"] == "exact").sum()),
            "interpolated": int((data["label_method"] == "interpolated").sum()),
        }
    metrics = {
        "horizon_s": HORIZON_S, "max_previous_gap_s": MAX_HISTORY_GAP_S,
        "max_bracket_side_s": MAX_BRACKET_S, "moving_threshold_kn": MOVING_KN,
        "selection_rule": "lowest moving-vessel median error on November validation anchors",
        "selected_model": selected, "split_counts": counts, "backend": backend,
        "metrics": {"validation": validation, "test": test},
    }
    return metrics, forecasts, errors


def save_metrics(metrics, path):
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_replay(locations, forecasts, errors, selected, path):
    for i, row in enumerate(locations):
        models = {}
        for name, offsets in forecasts.items():
            lat, lon = destination(row, *offsets[i])
            models[name] = {"latitude": lat, "longitude": lon, "error_m": float(errors[name][i])}
        row.update(selected_model=selected, predictions=models)
    locations.sort(key=lambda row: (row["observed_at"], row["vessel_id"]))
    with path.open("w", encoding="utf-8") as dest:
        for row in locations:
            dest.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def run_experiment(raw_dir: Path, output_dir: Path, backend="huggingface") -> None:
    """Prepare historical AIS, fit on September/October and score November/December."""
    frame, locations = prepare(raw_dir)
    metrics, forecasts, errors = evaluate(frame, backend)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        tmp = Path(staging)
        frame.to_parquet(tmp / "prepared.parquet", index=False)
        save_metrics(metrics, tmp / "metrics.json")
        write_replay(locations, forecasts, errors, metrics["selected_model"], tmp / "predictions.jsonl")
        for artifact in ("prepared.parquet", "predictions.jsonl", "metrics.json"):
            (tmp / artifact).replace(output_dir / artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="directory of ais_*.jsonl sessions")
    inputs.add_argument("--prepared", type=Path, help="reproduce metrics from the position-free Parquet sample")
    parser.add_argument("--output-dir", type=Path, default=Path("downstream_analysis/results"))
    parser.add_argument("--backend", choices=["huggingface", "python"], default="huggingface")
    args = parser.parse_args()
    if args.prepared is None:
        run_experiment(args.raw_dir, args.output_dir, args.backend)
    else:
        frame = pd.read_parquet(args.prepared)
        metrics, _, _ = evaluate(frame, args.backend)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as staging:
            path = Path(staging) / "metrics.json"
            save_metrics(metrics, path)
            path.replace(args.output_dir / "metrics.json")
    print(f"Results: {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
