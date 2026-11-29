from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import pairwise
from math import hypot
from typing import TYPE_CHECKING

import cv2
import numpy as np

from monitor_config import EPSILON, MonitorConfig, Point

if TYPE_CHECKING:
    from detector import Detection


Box = tuple[float, float, float, float]


def polygon_coverage(polygon: tuple[Point, ...], box: Box) -> float:
    """Return the portion of the visible box covered by the polygon."""
    left, top, right, bottom = box
    clipped = polygon
    for axis, boundary, direction in ((0, left, 1), (0, right, -1), (1, top, 1), (1, bottom, -1)):
        vertices = []
        for first, second in pairwise((*clipped, clipped[0])):
            first_inside = direction * (first[axis] - boundary) >= 0
            second_inside = direction * (second[axis] - boundary) >= 0
            if first_inside != second_inside:
                fraction = (boundary - first[axis]) / (second[axis] - first[axis])
                other = 1 - axis
                value = first[other] + fraction * (second[other] - first[other])
                vertices.append((boundary, value) if axis == 0 else (value, boundary))
            if second_inside:
                vertices.append(second)
        if len(vertices) < 3:
            return 0.0
        clipped = tuple(vertices)

    # With a concave input, bridges along the clipping edges cancel in the signed area.
    points = tuple((x - left, y - top) for x, y in clipped)
    area = abs(sum(x1 * y2 - y1 * x2 for (x1, y1), (x2, y2) in pairwise((*points, points[0])))) / 2
    return min(1.0, area / ((right - left) * (bottom - top)))


@dataclass(frozen=True)
class SpatialEvent:
    timestamp: str
    frame_number: int
    track_id: int
    object_class: str
    event_type: str
    region: str
    confidence: float | None


@dataclass
class LineObservation:
    stable_side: int = 0
    last_side: int = 0
    previous: tuple[float, float] | None = None
    touched_segment: bool = False
    crossed_segment: bool = False

    def update(self, distance: float, position: float, tolerance: float) -> int:
        """Return +1 for IN, -1 for OUT, or 0 while no crossing is confirmed."""
        side = 0 if abs(distance) <= EPSILON else (1 if distance > 0 else -1)
        if self.previous is not None:
            previous_distance, previous_position = self.previous
            if side == 0:
                # A sample on the line can start or extend contact with the finite segment.
                if abs(previous_distance) > EPSILON:
                    self.touched_segment = -EPSILON <= position <= 1 + EPSILON
                elif min(position, previous_position) <= 1 + EPSILON and max(position, previous_position) >= -EPSILON:
                    self.touched_segment = True
            elif self.last_side and side != self.last_side:
                if abs(previous_distance) <= EPSILON:
                    self.crossed_segment = self.touched_segment
                else:
                    fraction = previous_distance / (previous_distance - distance)
                    intersection = previous_position + fraction * (position - previous_position)
                    self.crossed_segment = -EPSILON <= intersection <= 1 + EPSILON

        self.previous = (distance, position)
        if side == 0:
            return 0
        self.last_side = side
        if abs(distance) <= tolerance:
            return 0

        direction = side if self.stable_side == -side and self.crossed_segment else 0
        self.stable_side = side
        self.crossed_segment = False
        return direction


@dataclass(frozen=True)
class CountingLine:
    start: Point
    end: Point

    def coordinates(self, point: Point) -> tuple[float, float]:
        """Measure signed distance and fractional position along the directed line."""
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        x, y = point[0] - self.start[0], point[1] - self.start[1]
        length = hypot(dx, dy)
        return (dx * y - dy * x) / length, (dx * x + dy * y) / (length * length)


@dataclass
class TrackState:
    last_seen: int
    inside: set[str] = field(default_factory=set)
    lines: defaultdict[str, LineObservation] = field(default_factory=lambda: defaultdict(LineObservation))


@dataclass(frozen=True)
class MonitorFrame:
    events: list[SpatialEvent]
    violations: dict[int, set[str]]
    anchors: dict[int, SpatialAnchors] = field(default_factory=dict)


@dataclass(frozen=True)
class SpatialAnchors:
    zone: Point | None
    line: Point | None


class SpatialMonitor:
    """Evaluate normalized points or box coverage for one video source."""

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config
        self.frame_number = 0
        self.event_count = 0
        self.line_counts = {line.name: (0, 0) for line in config.lines}
        self._tracks: dict[int, TrackState] = {}
        self._zones = {
            zone.name: np.asarray(zone.points, dtype=np.float32) for zone in config.zones
        }
        self._lines = {line.name: CountingLine(*line.points) for line in config.lines}

    def update(self, detections: list[Detection], frame_shape: tuple[int, ...]) -> MonitorFrame:
        self.frame_number += 1
        height, width = frame_shape[:2]
        tolerance = max(self.config.boundary_tolerance, EPSILON)
        events: list[SpatialEvent] = []
        violations: dict[int, set[str]] = {}
        anchors: dict[int, SpatialAnchors] = {}
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

        for detection in detections:
            track_id = detection.track_id
            if track_id is None or (
                self.config.classes and detection.class_name.casefold() not in self.config.classes
            ):
                continue

            left, top, right, bottom = detection.xyxy
            visible_box = (
                max(0.0, left / width), max(0.0, top / height),
                min(1.0, right / width), min(1.0, bottom / height),
            )
            vl, vt, vr, vb = visible_box
            if vl >= vr or vt >= vb:
                continue
            state = self._tracks.get(track_id)
            if state is None:
                state = TrackState(self.frame_number - 1)
                self._tracks[track_id] = state
            if state.last_seen == self.frame_number:
                continue
            if state.last_seen != self.frame_number - 1:
                state.lines.clear()
            state.last_seen = self.frame_number
            bottom_center = ((left + right) / (2 * width), bottom / height)
            box_center = ((vl + vr) / 2, (vt + vb) / 2)
            by_method = {"bottom_center": bottom_center, "box_center": box_center}
            points = SpatialAnchors(
                zone=by_method.get(self.config.zone_method) if self._zones else None,
                line=by_method[self.config.line_anchor] if self._lines else None,
            )
            if self.config.show_anchors:
                anchors[track_id] = points
            transitions = self._evaluate(state, points, visible_box, tolerance)
            events.extend(
                SpatialEvent(timestamp, self.frame_number, track_id, detection.class_name,
                             event_type, region, detection.confidence)
                for event_type, region in transitions
            )
            if state.inside:
                violations[track_id] = state.inside.copy()

        expired = [
            track_id for track_id, state in self._tracks.items()
            if self.frame_number - state.last_seen >= self.config.stale_frames
        ]
        for track_id in expired:
            del self._tracks[track_id]
        self.event_count += len(events)
        return MonitorFrame(events, violations, anchors)

    def _evaluate(
        self, state: TrackState, points: SpatialAnchors, visible_box: Box, tolerance: float,
    ) -> list[tuple[str, str]]:
        transitions = []
        for zone in self.config.zones:
            name = zone.name
            was_inside = name in state.inside
            if points.zone is None:
                coverage = polygon_coverage(zone.points, visible_box)
                threshold = self.config.minimum_overlap
                if was_inside:
                    threshold = max(0.0, threshold - tolerance)
                is_inside = coverage > EPSILON and coverage + EPSILON >= threshold
            else:
                distance = cv2.pointPolygonTest(self._zones[name], points.zone, True)
                is_inside = distance >= -tolerance if was_inside else distance > tolerance
            if is_inside and not was_inside:
                state.inside.add(name)
                transitions.append(("ZONE_ENTRY", name))
            elif not is_inside and was_inside:
                state.inside.remove(name)
                transitions.append(("ZONE_EXIT", name))

        if points.line is None:
            return transitions
        for name, line in self._lines.items():
            observation = state.lines[name]
            direction = observation.update(*line.coordinates(points.line), tolerance)
            entries, exits = self.line_counts[name]
            if direction > 0:
                self.line_counts[name] = (entries + 1, exits)
                transitions.append(("LINE_CROSSING_IN", name))
            elif direction < 0:
                self.line_counts[name] = (entries, exits + 1)
                transitions.append(("LINE_CROSSING_OUT", name))
        return transitions
