from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from detector import Detection


Point = tuple[float, float]


@dataclass
class TrackPath:
    points: deque[Point]
    last_seen: int


class TrackHistory:
    """Remember recent box centers and all confirmed IDs for one video source."""

    def __init__(self, *, max_points: int = 32, stale_frames: int = 30) -> None:
        self.max_points = max_points
        self.stale_frames = stale_frames
        self.frame_number = 0
        self.paths: dict[int, TrackPath] = {}
        self.seen_ids: set[int] = set()

    @property
    def unique_count(self) -> int:
        return len(self.seen_ids)

    def update(self, detections: list[Detection]) -> dict[int, deque[Point]]:
        self.frame_number += 1
        active = {}
        for detection in detections:
            track_id = detection.track_id
            if track_id is None or track_id in active:
                continue
            if track_id not in self.paths:
                self.paths[track_id] = TrackPath(deque(maxlen=self.max_points), self.frame_number)
            path = self.paths[track_id]
            x1, y1, x2, y2 = detection.xyxy
            path.points.append(((x1 + x2) / 2, (y1 + y2) / 2))
            path.last_seen = self.frame_number
            self.seen_ids.add(track_id)
            active[track_id] = path.points

        stale = [
            track_id for track_id, path in self.paths.items()
            if self.frame_number - path.last_seen >= self.stale_frames
        ]
        for track_id in stale:
            del self.paths[track_id]
        return active
