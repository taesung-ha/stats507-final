"""Launch with: streamlit run downstream_analysis/dashboard.py"""
import json
import math
import time
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from replay import (
    DEFAULT_TABLE, DEMO, HERE, default_file, dynamo_table, issue_payload, iso,
    query_track, read_predictions, timestamp, verification_payload,
)


MODEL_NAMES = {
    "last_position": "Last known position",
    "constant_velocity": "Constant velocity",
    "random_forest": "Random forest correction",
}


@st.cache_data(show_spinner=False)
def archive(path, modified):
    return read_predictions(path)


def as_of(rows, clock):
    visible = []
    for row in rows:
        if timestamp(row["observed_at"]) <= clock:
            item = {"issued": issue_payload(row)}
            if timestamp(row["available_at"]) <= clock:
                item["verification"] = verification_payload(row)
            visible.append(item)
    return visible


def draw_map(origins, forecast, verification):
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    ax.set_facecolor("#edf5f6")
    xs = [float(row["longitude"]) for row in origins]
    ys = [float(row["latitude"]) for row in origins]
    ax.plot(xs, ys, ".-", color="#567984", lw=1.5, label="Previous forecast origins")
    fx, fy = float(forecast["longitude"]), float(forecast["latitude"])
    ax.plot([xs[-1], fx], [ys[-1], fy], "--", lw=1, color="#985100")
    ax.scatter(xs[-1], ys[-1], s=85, facecolors="none", edgecolors="#0c3d50",
               lw=2, label="Forecast origin", zorder=4)
    ax.scatter(fx, fy, marker="^", color="#c86600", s=65, label="5-minute forecast", zorder=3)
    if verification:
        ax.scatter(float(verification["target_longitude"]), float(verification["target_latitude"]),
                   marker="x", s=65, lw=2, color="#7c284c", label="AIS reference", zorder=5)
    ax.set_aspect(1 / max(0.05, math.cos(math.radians(ys[-1]))), adjustable="box")
    # Maintain a readable local scale even when a stationary vessel reports identical points.
    for limits, setter in [(ax.dataLim.intervalx, ax.set_xlim), (ax.dataLim.intervaly, ax.set_ylim)]:
        mid = (limits[0] + limits[1]) / 2
        span = max(0.0006, (limits[1] - limits[0]) * 1.35)
        setter(mid - span / 2, mid + span / 2)
    border = HERE.parent / "flink-kafka-reader" / "port_area_draft.geojson"
    if border.is_file():
        ring = json.loads(border.read_text())["features"][0]["geometry"]["coordinates"][0]
        ax.plot(*zip(*ring), color="#39735e", alpha=0.65, lw=1, ls=":", label="Port geofence")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=8)
    ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
    ax.grid(alpha=0.18)
    ax.legend(loc="best", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)


def present(records):
    if not records:
        st.info("Waiting for the first forecast.")
        return
    records = sorted(records, key=lambda item: timestamp(item["issued"]["observed_at"]))
    scored = sorted((item for item in records if item.get("verification")),
                    key=lambda item: timestamp(item["verification"]["available_at"]))
    view = st.radio("Forecast", ["Latest update", "Latest issued", "Latest verified", "Choose issue time"],
                    horizontal=True)
    if view == "Latest verified" and not scored:
        st.info("The replay has not received a verification for this vessel yet.")
        return
    if view == "Choose issue time":
        choices = {item["issued"]["observed_at"]: item for item in reversed(records)}
        chosen = choices[st.selectbox("Issue time (UTC)", choices)]
    else:
        chosen = records[-1]
        if scored:
            last_verified = scored[-1]
            verified_at = timestamp(last_verified["verification"]["available_at"])
            if view == "Latest verified" or (view == "Latest update" and
                                              verified_at >= timestamp(chosen["issued"]["observed_at"])):
                chosen = last_verified
    origin = chosen["issued"]
    method = st.selectbox("Forecast model", ["Validation selection", *origin["predictions"]],
                          format_func=lambda value: MODEL_NAMES.get(value, value))
    if method == "Validation selection":
        method = origin["selected_model"]
    verification = chosen.get("verification")
    issued_time = timestamp(origin["observed_at"])
    recent = [item["issued"] for item in records
              if issued_time - timedelta(minutes=15) <= timestamp(item["issued"]["observed_at"]) <= issued_time]
    a, b, c = st.columns(3)
    a.metric("Observed speed", f"{float(origin['sog']):.1f} kn")
    b.metric("Target (UTC)", timestamp(origin["target_at"]).strftime("%H:%M:%S"))
    error = verification["errors_m"][method] if verification else None
    c.metric("Position error", "Pending" if error is None else f"{float(error):,.1f} m")
    st.caption(f"{MODEL_NAMES.get(method, method)} · Issued {origin['observed_at']} · "
               f"Target {origin['target_at']}")
    draw_map(recent, origin["predictions"][method], verification)
    if verification:
        st.caption(f"Reference: {verification['label_method']} · Available at {verification['available_at']}")
    else:
        st.caption("Reference pending. Its position and forecast error appear after verification.")


def archive_view():
    path = Path(st.sidebar.text_input("Predictions file", str(default_file()))).expanduser()
    if not path.is_file():
        st.info("Choose a predictions file or generate one with the forecast experiment.")
        return
    try:
        rows = archive(str(path), path.stat().st_mtime_ns)
    except (OSError, UnicodeError, ValueError) as exc:
        st.error(f"Cannot read predictions: {exc}")
        return
    if not rows:
        st.info("This file contains no forecasts.")
        return
    label = "Synthetic demonstration" if path.resolve() == DEMO else path.name
    st.caption(f"Local archive · {label} · Forecasts with a reference position")
    dates = sorted({r["observed_at"][:10] for r in rows})
    date = st.sidebar.selectbox("Issue date (UTC)", dates)
    vessels = {}
    for row in rows:
        if row["observed_at"].startswith(date):
            vessels.setdefault(row["vessel_id"], []).append(row)
    ids = sorted(vessels, key=lambda key: (-sum(row["sog"] >= 1 for row in vessels[key]),
                                           -len(vessels[key]), key))
    vessel = st.sidebar.selectbox("Vessel", ids)
    rows = vessels[vessel]
    instants = sorted({timestamp(row[key]) for row in rows for key in ("observed_at", "available_at")})
    autoplay = st.sidebar.toggle("Play from first forecast", value=False)
    speed = st.sidebar.select_slider("Playback speed", [1, 10, 60, 120, 600], value=60,
                                     format_func=lambda value: f"{value}×", disabled=not autoplay)
    playback_key = (str(path), date, vessel, speed)
    if autoplay:
        if st.session_state.get("playback_key") != playback_key:
            st.session_state["playback_key"] = playback_key
            st.session_state["started_at"] = time.monotonic()
    else:
        st.session_state.pop("playback_key", None)
        moving = [row for row in rows if row["sog"] >= 1]
        first_result = min(timestamp(row["available_at"]) for row in moving or rows)
        cursor = st.select_slider("Replay time (UTC)", options=instants, value=first_result, format_func=iso)

    @st.fragment(run_every=1 if autoplay else None)
    def render():
        if autoplay:
            elapsed = (time.monotonic() - st.session_state["started_at"]) * speed
            clock = min(instants[-1], instants[0] + timedelta(seconds=elapsed))
        else:
            clock = cursor
        st.caption(f"Replay clock {iso(clock)} · Vessel {vessel}")
        present(as_of(rows, clock))

    render()


def dynamo_view():
    table_name = st.sidebar.text_input("DynamoDB table", DEFAULT_TABLE)
    region = st.sidebar.text_input("AWS region", "us-east-1")
    endpoint = st.sidebar.text_input("Endpoint URL (optional)", "", placeholder="http://localhost:8000")
    run_id = st.sidebar.text_input("Replay run ID").strip()
    if not run_id:
        st.info("Enter the run ID printed by the replay writer.")
        return

    @st.fragment(run_every=3)
    def render():
        try:
            table = dynamo_table(table_name, region, endpoint or None)
            manifest = table.get_item(Key={"track_id": f"{run_id}#manifest", "observed_at": "run"},
                                      ConsistentRead=True).get("Item")
            if not manifest:
                st.info("Waiting for this run to start.")
                return
            st.caption(f"DynamoDB replay · {manifest['source']} · Updates every 3 seconds")
            vessels = [row["observed_at"] for row in query_track(table, f"{run_id}#catalog")]
            if not vessels:
                st.info("Waiting for the first forecast.")
                return
            vessel = st.selectbox("Vessel", vessels)
            records = query_track(table, f"{run_id}#vessel#{vessel}")
        except (ClientError, BotoCoreError, ValueError) as exc:
            st.error(f"DynamoDB connection failed: {exc}")
            return
        dates = sorted({item["issued"]["observed_at"][:10] for item in records})
        if dates:
            date = st.selectbox("Issue date (UTC)", dates)
            present([item for item in records if item["issued"]["observed_at"].startswith(date)])

    render()


st.set_page_config(page_title="Vessel position forecasts", layout="centered")
st.title("Vessel position forecasts")
st.subheader("Five-minute AIS replay")
source = st.sidebar.radio("Source", ["Local archive", "DynamoDB"])
if source == "Local archive":
    archive_view()
else:
    dynamo_view()
