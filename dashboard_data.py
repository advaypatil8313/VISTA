from collections.abc import Iterable
import csv
from datetime import datetime, timezone
import io
import json
from math import isfinite
from pathlib import Path


OUTPUTS = Path(__file__).resolve().parent / "outputs"
BENCHMARKS = OUTPUTS / "benchmarks"
RELEASE_RESULTS = OUTPUTS.with_name("results")
EVENTS = OUTPUTS / "events"
EVENT_COLUMNS = ("timestamp", "frame_number", "track_id", "object_class", "event_type", "region", "confidence")
EVENT_TYPES = {"ZONE_ENTRY", "ZONE_EXIT", "LINE_CROSSING_IN", "LINE_CROSSING_OUT"}


def local_files(directory: Path, suffixes: Iterable[str]) -> list[Path]:
    try:
        return sorted(
            (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in suffixes),
            reverse=True,
        )
    except OSError:
        return []


def _numeric(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def load_benchmark(path: Path) -> dict:
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict) or not isinstance(report.get("results"), list):
            raise ValueError("expected a benchmark report with a results array")
        for name in ("environment", "input", "settings"):
            if not isinstance(report.get(name, {}), dict):
                raise ValueError(f"invalid {name} metadata")
        for row in report["results"]:
            if row["backend"] not in ("torch", "onnx") or row["imgsz"] not in (320, 640):
                raise ValueError("invalid benchmark backend or resolution")
            if not isinstance(row["execution"], str):
                raise ValueError("missing execution label")
            memory = row.get("memory_bytes", {})
            if not isinstance(memory, dict) or not isinstance(memory.get("after", {}), dict):
                raise ValueError("invalid memory measurements")
            for boundary in ("model_only", "pipeline"):
                stats = row["timings"][boundary]
                if not all(_numeric(stats[key]) for key in ("mean_ms", "median_ms", "p95_ms", "fps")):
                    raise ValueError("invalid latency statistics")
                speedup = stats.get("speedup_vs_same_backend_cpu")
                if speedup is not None and not _numeric(speedup):
                    raise ValueError("invalid CPU speedup")
        return report
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"{path.name}: {error}") from error


def load_events(path: Path) -> tuple[list[dict], int]:
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                return [], 0
            if not set(EVENT_COLUMNS) <= set(reader.fieldnames):
                raise ValueError("missing event columns")
            rows, skipped = [], 0
            for row in reader:
                try:
                    timestamp = datetime.fromisoformat(row["timestamp"])
                    if timestamp.tzinfo is None:
                        raise ValueError("timestamp needs a timezone")
                    timestamp = timestamp.astimezone(timezone.utc).isoformat(timespec="milliseconds")
                    frame, track = int(row["frame_number"]), int(row["track_id"])
                    confidence = None if row["confidence"] == "" else float(row["confidence"])
                    if (frame < 1 or track < 0 or row["event_type"] not in EVENT_TYPES
                        or not row["object_class"].strip() or not row["region"].strip()
                        or (confidence is not None and not 0 <= confidence <= 1)):
                        raise ValueError("invalid event")
                    rows.append(dict(zip(EVENT_COLUMNS, (
                        timestamp, frame, track, row["object_class"], row["event_type"], row["region"], confidence,
                    ), strict=True)))
                except (ValueError, TypeError, AttributeError):
                    skipped += 1
            return rows, skipped
    except (OSError, ValueError, csv.Error) as error:
        raise ValueError(f"{path.name}: {error}") from error


def filter_events(rows: list[dict], kinds: list[str], classes: list[str], track_id: int | None) -> list[dict]:
    return [
        row for row in rows
        if (not kinds or row["event_type"] in kinds)
        and (not classes or row["object_class"] in classes)
        and (track_id is None or row["track_id"] == track_id)
    ]


def event_csv(rows: list[dict]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=EVENT_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()
