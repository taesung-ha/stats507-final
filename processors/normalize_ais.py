"""Validate AISStream envelopes and normalize supported vessel position reports.

normalize_ais_record() is shared by the streaming pipeline and this module's
batch JSONL command. Required identity, position, and timestamp errors raise
InvalidRecord; recognized control messages return None. Selected optional
navigation fields become None when invalid or unavailable. The batch command
writes normalized observations and rejected input lines to separate files.
"""

import argparse
import json
import math
import re

from datetime import datetime, timezone
from pathlib import Path


SUPPORTED_MESSAGE_TYPES = {
    "PositionReport",
    "StandardClassBPositionReport",
    "ExtendedClassBPositionReport",
}

CONTROL_MESSAGE_TYPES = {
    "SubscriptionConfirmation",
}

# Common collector/producer UTC forms, including AISStream's nanosecond suffix.
UTC_TIMESTAMP = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2})[T ]([0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.([0-9]+))?(?:Z|\+00:00| \+0000 UTC)"
)
UTC_LABEL = re.compile(r"\s+UTC$")
EXCESS_FRACTION = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{6})\d+")
COMPACT_OFFSET = re.compile(r"\s*([+-]\d{2})(\d{2})$")


class InvalidRecord(ValueError):
    """Signal that an input record violates a required normalization rule."""


def write_jsonl(file, record):
    """Write one strict JSON record per line, rejecting non-finite JSON numbers."""
    file.write(
        json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def reject_nonstandard_number(value):
    """Serve as json.loads parse_constant callback for nonstandard number tokens."""
    # Reject NaN/Infinity tokens, which json.loads otherwise accepts by default.
    raise ValueError(f"Non-standard JSON number: {value}")


def require_dict(value, reason):
    """Require an object-shaped value, using reason as the validation error code."""
    if not isinstance(value, dict):
        raise InvalidRecord(reason)

    return value


def clean_ship_name(value):
    """Strip AIS name padding; return None for non-string or empty values."""
    if not isinstance(value, str):
        return None

    # Remove whitespace, @ padding, and null characters from both ends.
    value = value.strip(" @\x00")

    return value or None


def finite_number(value):
    """Return a finite float for numeric input, or None; do not coerce strings."""
    # Reject booleans explicitly because bool is a subclass of int in Python.
    if isinstance(value, bool):
        return None

    if not isinstance(value, (int, float)):
        return None

    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None

    return number if math.isfinite(number) else None


def number_in_range(value, minimum, maximum):
    """Return a finite float within inclusive bounds, otherwise None."""
    number = finite_number(value)

    if number is None:
        return None

    if not minimum <= number <= maximum:
        return None

    return number


def normalize_heading(value):
    """Return a whole-degree heading from 0 through 359, or None."""
    # Map out-of-range sentinels such as 511 to None; require whole degrees.
    number = number_in_range(value, 0, 359)

    if number is None or not number.is_integer():
        return None

    return int(number)


def normalize_cog(value):
    """Return course over ground in degrees from 0 through 359.9, or None."""
    return number_in_range(value, 0, 359.9)


def normalize_sog(value):
    """Return speed over ground in knots from 0 through the capped value 102.2."""
    # Expect speed over ground in knots as supplied by AISStream.
    # 102.3 means unavailable and is rejected by the range check.
    # Preserve 102.2 as a capped value; the output adds an at-or-above-limit flag.
    return number_in_range(value, 0, 102.2)


def normalize_boolean(value):
    """Accept actual booleans only; preserve unknown or invalid values as None."""
    return value if isinstance(value, bool) else None


def normalize_mmsi(value):
    """Return a nonzero nine-digit MMSI string, or raise InvalidRecord."""
    if isinstance(value, bool):
        raise InvalidRecord("invalid_mmsi")

    if isinstance(value, int):
        if not 1 <= value <= 999_999_999:
            raise InvalidRecord("invalid_mmsi")

        # Restore leading zeros lost when the identifier is supplied as an integer.
        return str(value).zfill(9)

    if isinstance(value, str):
        value = value.strip()

        if len(value) == 9 and value.isascii() and value.isdecimal() and value != "000000000":
            return value

    raise InvalidRecord("invalid_or_missing_mmsi")


def normalize_utc_time(value, field_name):
    """Parse an aware source timestamp and return a UTC ISO string with microseconds."""
    return _utc_time_fields(value, field_name)[0]


def _utc_time_fields(value, field_name):
    """Return both the public ISO timestamp and the validated datetime used for ordering."""
    if not isinstance(value, str):
        raise InvalidRecord(f"invalid_or_missing_{field_name}")

    text = value.strip()
    if not text:
        raise InvalidRecord(f"invalid_or_missing_{field_name}")
    match = UTC_TIMESTAMP.fullmatch(text)
    if match:
        fraction = (match[3] or "")[:6].ljust(6, "0")
        utc_text = f"{match[1]}T{match[2]}.{fraction}"
        try:
            parsed = datetime.fromisoformat(utc_text + "+00:00")
        except ValueError as error:
            raise InvalidRecord(f"invalid_{field_name}_format") from error
        return utc_text + "Z", parsed

    # Handle other offsets, separators and unusual provider spacing on the general path.
    text = UTC_LABEL.sub("", text)
    text = EXCESS_FRACTION.sub(r"\1", text)
    text = COMPACT_OFFSET.sub(r"\1:\2", text)

    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise InvalidRecord(
            f"invalid_{field_name}_format"
        ) from error

    # Reject naive timestamps rather than guessing their timezone.
    if parsed.tzinfo is None:
        raise InvalidRecord(f"missing_{field_name}_timezone")

    utc = parsed.astimezone(timezone.utc)
    return utc.isoformat(timespec="microseconds").replace("+00:00", "Z"), utc


def normalize_ais_record(record):
    """Return a common observation schema for a supported AIS position report.

    Return None for recognized control messages. Raise InvalidRecord for source
    errors, unsupported message types, malformed required objects, or invalid
    required fields. Normalize selected optional fields to None when unusable.
    This function does not deduplicate, geofence, or assign a message_id.
    """
    observation, _ = _normalize_ais_record(record)
    return observation


def normalize_ais_record_with_event_millis(record):
    """Return the same observation plus epoch milliseconds for Flink; control messages yield (None, None)."""
    observation, event_datetime = _normalize_ais_record(record)
    if event_datetime is None:
        return None, None
    return observation, int(event_datetime.timestamp() * 1000)


def _normalize_ais_record(record):
    record = require_dict(record, "record_not_object")

    payload = require_dict(
        record.get("raw_payload"),
        "raw_payload_not_object",
    )

    # Treat an explicit provider error as invalid input, not a position report.
    if "error" in payload or "Error" in payload:
        raise InvalidRecord("source_error")

    message_type = payload.get("MessageType")

    if not isinstance(message_type, str):
        raise InvalidRecord("invalid_or_missing_message_type")

    if message_type in CONTROL_MESSAGE_TYPES:
        return None, None

    if message_type not in SUPPORTED_MESSAGE_TYPES:
        raise InvalidRecord("unsupported_message_type")

    metadata = require_dict(
        payload.get("MetaData"),
        "metadata_not_object",
    )

    container = require_dict(
        payload.get("Message"),
        "message_container_not_object",
    )

    message = require_dict(
        container.get(message_type),
        "message_body_not_object",
    )

    # If the provider supplies a validity flag, require a boolean that is not False.
    source_valid = message.get("Valid")

    if source_valid is not None:
        if not isinstance(source_valid, bool):
            raise InvalidRecord("invalid_valid_flag")

        if source_valid is False:
            raise InvalidRecord("source_marked_invalid")

    mmsi = normalize_mmsi(metadata.get("MMSI"))


    # Cross-check the metadata identity against the report identity when available.
    if message.get("UserID") is not None:
        message_mmsi = normalize_mmsi(message["UserID"])

        if message_mmsi != mmsi:
            raise InvalidRecord("mmsi_mismatch")

    # Position is required: reject unavailable sentinels and out-of-range coordinates.
    latitude = number_in_range(
        message.get("Latitude"), -90, 90
    )
    longitude = number_in_range(
        message.get("Longitude"), -180, 180
    )

    if latitude is None:
        raise InvalidRecord("invalid_or_missing_latitude")

    if longitude is None:
        raise InvalidRecord("invalid_or_missing_longitude")

    event_time, event_datetime = _utc_time_fields(
        metadata.get("time_utc"), "event_time"
    )
    # Keep collector receipt time separate from the provider event timestamp.
    ingested_at = normalize_utc_time(
        record.get("ingested_at"), "ingested_at"
    )

    connection_id = record.get("connection_id")

    if not isinstance(connection_id, str) or not connection_id.strip():
        raise InvalidRecord("invalid_or_missing_connection_id")

    sog = normalize_sog(message.get("Sog"))

    return {
        "schema_version": 1,
        "source": "aisstream",
        "connection_id": connection_id.strip(),
        "message_type": message_type,

        # AIS protocol message type number, not a unique observation or event ID.
        "ais_message_id": message.get("MessageID"),
        "repeat_indicator": message.get("RepeatIndicator"),

        "mmsi": mmsi,
        "ship_name": clean_ship_name(metadata.get("ShipName")),

        # Use the provider metadata timestamp as the event-time basis.
        # Do not assume this is the exact time the vessel measured its position.
        "event_time": event_time,
        "event_time_basis": "aisstream_metadata_time_utc",
        "source_time_raw": metadata.get("time_utc"),
        "ingested_at": ingested_at,
        "ais_timestamp_second": message.get("Timestamp"),

        "latitude": latitude,
        "longitude": longitude,
        "position_accuracy": normalize_boolean(
            message.get("PositionAccuracy")
        ),

        "sog": sog,
        "sog_at_or_above_limit": (
            None if sog is None else sog == 102.2
        ),
        "cog": normalize_cog(message.get("Cog")),
        "true_heading": normalize_heading(
            message.get("TrueHeading")
        ),

        # Preserve the provider value without unit conversion or sentinel decoding.
        "rate_of_turn_raw": message.get("RateOfTurn"),
        "navigational_status": message.get("NavigationalStatus"),
        "raim": normalize_boolean(message.get("Raim")),
        "valid": source_valid,

        "assigned_mode": message.get("AssignedMode"),
        "class_b_unit": message.get("ClassBUnit"),
        "communication_state": message.get("CommunicationState"),

        "reported_name": clean_ship_name(message.get("Name")),
        "ship_type": message.get("Type"),
        "dimension": message.get("Dimension"),
        "fix_type": message.get("FixType"),
    }, event_datetime


def normalize_file(input_path, output_path, quarantine_path):
    """Normalize a JSONL file and return counts for each processing outcome.

    Overwrite the output files, keeping invalid input lines with error reasons
    and source line numbers in quarantine. Recognized control records are skipped.
    Input, normalized output, and quarantine paths must be distinct."""
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    quarantine_path = Path(quarantine_path).resolve()

    if len({input_path, output_path, quarantine_path}) != 3:
        raise ValueError("Input and output paths must be different.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quarantine_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {
        "total": 0,
        "normalized": 0,
        "skipped": 0,
        "quarantine": 0,
    }

    with (
        input_path.open("r", encoding="utf-8") as input_file,
        output_path.open("w", encoding="utf-8") as output_file,
        quarantine_path.open("w", encoding="utf-8") as quarantine_file,
    ):
        for line_number, line in enumerate(input_file, start=1):
            counts["total"] += 1

            # Retain the input file and line number for tracing rejected records.
            lineage = {
                "source_file": input_path.name,
                "line_number": line_number,
            }

            try:
                record = json.loads(
                    line,
                    parse_constant=reject_nonstandard_number,
                )
            except ValueError as error:
                write_jsonl(quarantine_file, {
                    **lineage,
                    "reason": "invalid_json",
                    "error": str(error),
                    "raw_line": line.rstrip("\n"),
                })
                counts["quarantine"] += 1
                continue

            try:
                observation = normalize_ais_record(record)
            except InvalidRecord as error:
                write_jsonl(quarantine_file, {
                    **lineage,
                    "reason": str(error),
                    "raw_line": line.rstrip("\n"),
                })
                counts["quarantine"] += 1
                continue

            if observation is None:
                counts["skipped"] += 1
                continue

            write_jsonl(output_file, {
                **observation,
                "source_file": input_path.name,
                "source_line_number": line_number,
            })
            counts["normalized"] += 1

    # Every input line must be accounted for in exactly one outcome counter.
    if counts["total"] != (
        counts["normalized"]
        + counts["skipped"]
        + counts["quarantine"]
    ):
        raise RuntimeError("Record count mismatch.")

    print(f"Total records:       {counts['total']}")
    print(f"Normalized records:  {counts['normalized']}")
    print(f"Skipped records:     {counts['skipped']}")
    print(f"Quarantined records: {counts['quarantine']}")
    print(f"Normalized output:   {output_path}")
    print(f"Quarantine output:   {quarantine_path}")

    return counts


def find_project_root():
    """Find an ancestor containing data/raw, or require an explicit project root."""
    for directory in Path(__file__).resolve().parents:
        if (directory / "data" / "raw").is_dir():
            return directory

    raise RuntimeError(
        "Could not find data/raw in parent directories. "
        "Use --project-root to specify the project directory."
    )


def main():
    """Normalize an explicit raw file or the last filename in the raw directory."""
    parser = argparse.ArgumentParser(
        description="Normalize a completed AISStream raw JSONL file."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Project directory containing data/raw.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Raw JSONL file. Defaults to the latest filename.",
    )
    args = parser.parse_args()

    project_root = (
        args.project_root.expanduser().resolve()
        if args.project_root is not None
        else find_project_root()
    )

    if args.input is not None:
        input_path = args.input.expanduser().resolve()
    else:
        # Timestamp-prefixed filenames sort chronologically; this does not inspect file mtimes.
        raw_files = sorted(
            (project_root / "data" / "raw").glob("ais_*.jsonl")
        )

        if not raw_files:
            raise RuntimeError("No raw AIS JSONL files found.")

        input_path = raw_files[-1]

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    file_tag = input_path.stem.removeprefix("ais_")

    output_path = (
        project_root
        / "data"
        / "normalized"
        / f"vessel_observation_{file_tag}.jsonl"
    )
    quarantine_path = (
        project_root
        / "data"
        / "quarantine"
        / f"ais_quarantine_{file_tag}.jsonl"
    )

    print(f"Input file: {input_path}")

    normalize_file(
        input_path=input_path,
        output_path=output_path,
        quarantine_path=quarantine_path,
    )


if __name__ == "__main__":
    main()
