from dataclasses import dataclass
from itertools import combinations, pairwise
import json
from math import dist
from pathlib import Path

import cv2
import numpy as np


Point = tuple[float, float]
DEFAULT_CONFIG = Path(__file__).resolve().with_name("monitor.json")
INDUSTRIAL_CONFIG = DEFAULT_CONFIG.with_name("monitor.industrial.json")
EPSILON = 1e-7
ANCHOR_MODES = ("bottom_center", "box_center")
ZONE_METHODS = (*ANCHOR_MODES, "box_overlap")


@dataclass(frozen=True)
class Region:
    name: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class MonitorConfig:
    classes: frozenset[str]
    boundary_tolerance: float
    stale_frames: int
    zones: tuple[Region, ...]
    lines: tuple[Region, ...]
    zone_method: str = "bottom_center"
    line_anchor: str = "bottom_center"
    minimum_overlap: float = 0.25
    show_anchors: bool = False
    mirror_webcam: bool = False

    def __post_init__(self) -> None:
        if self.zone_method not in ZONE_METHODS:
            raise ValueError("zone_method must be bottom_center, box_center, or box_overlap")
        if self.line_anchor not in ANCHOR_MODES:
            raise ValueError("line_anchor must be bottom_center or box_center")
        if type(self.minimum_overlap) not in (int, float) or not 0 <= self.minimum_overlap <= 1:
            raise ValueError("minimum_overlap must be between 0 and 1")
        if type(self.show_anchors) is not bool:
            raise ValueError("show_anchors must be a boolean")
        if type(self.mirror_webcam) is not bool:
            raise ValueError("mirror_webcam must be a boolean")


def _intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    def cross(start: Point, end: Point, point: Point) -> float:
        return ((end[0] - start[0]) * (point[1] - start[1])
                - (end[1] - start[1]) * (point[0] - start[0]))

    for axis in (0, 1):
        if max(a[axis], b[axis]) < min(c[axis], d[axis]) or max(c[axis], d[axis]) < min(a[axis], b[axis]):
            return False
    return cross(a, b, c) * cross(a, b, d) <= 0 and cross(c, d, a) * cross(c, d, b) <= 0


def _simple_polygon(points: tuple[Point, ...]) -> bool:
    edges = list(pairwise((*points, points[0])))
    for (i, edge), (j, following) in combinations(enumerate(edges), 2):
        if j == i + 1 or (i == 0 and j == len(edges) - 1):
            continue
        if _intersects(*edge, *following):
            return False
    # Also reject adjacent edges that double back on themselves.
    for start, corner, end in zip(points, (*points[1:], points[0]), (*points[2:], *points[:2])):
        to_start = (start[0] - corner[0], start[1] - corner[1])
        to_end = (end[0] - corner[0], end[1] - corner[1])
        cross = to_start[0] * to_end[1] - to_start[1] * to_end[0]
        dot = to_start[0] * to_end[0] + to_start[1] * to_end[1]
        if abs(cross) <= EPSILON and dot > 0:
            return False
    return cv2.contourArea(np.asarray(points, dtype=np.float32)) > EPSILON


def _regions(items: object, kind: str, names: set[str]) -> tuple[Region, ...]:
    if not isinstance(items, list):
        raise ValueError(f"{kind} must be an array")
    regions = []
    for index, item in enumerate(items):
        field = f"{kind}[{index}]"
        if not isinstance(item, dict) or item.keys() - {"name", "enabled", "points"}:
            raise ValueError(f"{field} accepts only name, enabled and points")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip().casefold() in names:
            raise ValueError(f"{field}.name must be unique and non-empty")
        name = name.strip()
        names.add(name.casefold())
        enabled = item.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError(f"{field}.enabled must be a boolean")

        raw = item.get("points")
        zone = kind == "zones"
        if not isinstance(raw, list) or (len(raw) < 3 if zone else len(raw) != 2):
            raise ValueError(f"{field}.points needs " + ("at least three vertices" if zone else "two endpoints"))
        points = []
        for point in raw:
            if not isinstance(point, list) or len(point) != 2 or any(
                type(value) not in (int, float) or not 0 <= value <= 1 for value in point
            ):
                raise ValueError(f"{field}.points must contain [x, y] pairs between 0 and 1")
            points.append(tuple(point))
        vertices = tuple(points)
        valid_shape = _simple_polygon(vertices) if zone else dist(*vertices) > EPSILON
        if not valid_shape or len(set(vertices)) != len(vertices):
            raise ValueError(f"{field}.points must form " + ("a simple, nonzero polygon" if zone else "a nonzero line"))
        if enabled:
            regions.append(Region(name, vertices))
    return tuple(regions)


def parse_config(text: str) -> MonitorConfig:
    data = json.loads(text)
    fields = {
        "classes", "boundary_tolerance", "stale_frames", "zones", "lines",
        "zone_method", "line_anchor", "minimum_overlap", "show_anchors", "mirror_webcam",
    }
    if not isinstance(data, dict) or data.keys() - fields:
        raise ValueError("expected a monitoring object with recognized fields")
    classes = data.get("classes", [])
    if not isinstance(classes, list) or any(not isinstance(name, str) or not name.strip() for name in classes):
        raise ValueError("classes must be an array of non-empty class names")
    tolerance = data.get("boundary_tolerance", 0.01)
    if type(tolerance) not in (int, float) or not 0 <= tolerance < 0.5:
        raise ValueError("boundary_tolerance must be in [0, 0.5)")
    stale = data.get("stale_frames", 30)
    if type(stale) is not int or stale < 1:
        raise ValueError("stale_frames must be a positive integer")
    names: set[str] = set()
    return MonitorConfig(
        frozenset(name.strip().casefold() for name in classes), tolerance, stale,
        _regions(data.get("zones", []), "zones", names),
        _regions(data.get("lines", []), "lines", names),
        zone_method=data.get("zone_method", "bottom_center"),
        line_anchor=data.get("line_anchor", "bottom_center"),
        minimum_overlap=data.get("minimum_overlap", 0.25),
        show_anchors=data.get("show_anchors", False),
        mirror_webcam=data.get("mirror_webcam", False),
    )


def load_config(path: Path) -> MonitorConfig:
    try:
        return parse_config(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Monitor config {path}: {error}") from error
