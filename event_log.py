from collections.abc import Callable, Iterator
from contextlib import contextmanager
import csv
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from spatial import SpatialEvent


LOG_DIRECTORY = Path(__file__).resolve().parent / "outputs" / "events"


@contextmanager
def open_event_log(
    directory: Path = LOG_DIRECTORY,
) -> Iterator[tuple[Path, Callable[[list[SpatialEvent]], None]]]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = directory / f"events_{stamp}_{uuid4().hex}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[column.name for column in fields(SpatialEvent)])
        writer.writeheader()
        stream.flush()

        def write(events: list[SpatialEvent]) -> None:
            if events:
                writer.writerows(asdict(event) for event in events)
                stream.flush()

        yield path, write
