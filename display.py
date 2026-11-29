from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from math import hypot
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import cv2
import numpy as np

from preprocessing import prepare_frame

if TYPE_CHECKING:
    from detector import Detection, DetectionResult
    from spatial import SpatialAnchors, SpatialEvent, SpatialMonitor
    from tracker import Point, TrackHistory


WINDOW = "VISTA (Q quit, G grayscale, S snapshot)"
SNAPSHOTS = Path(__file__).resolve().parent / "outputs" / "snapshots"
GREEN = (45, 220, 90)
RED = (35, 45, 240)
AMBER = (15, 190, 255)


def save_snapshot(preview: np.ndarray) -> Path:
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S_%f.png")
    path = SNAPSHOTS / filename
    success, encoded = cv2.imencode(".png", preview)
    if not success:
        raise OSError(f"Could not encode snapshot: {path}")
    path.write_bytes(encoded.tobytes())
    return path


def draw_label(preview: np.ndarray, text: str, origin: tuple[int, int], scale: float) -> None:
    for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
        cv2.putText(
            preview, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
        )


def draw_detections(
    preview: np.ndarray, source_shape: tuple[int, ...], detections: list[Detection],
    paths: Iterable[Sequence[Point]] = (),
    violations: dict[int, set[str]] | None = None,
) -> None:
    height, width = preview.shape[:2]
    scale_x = width / source_shape[1]
    scale_y = height / source_shape[0]
    color = (255, 255, 255) if preview.ndim == 2 else GREEN
    for points in paths:
        if len(points) >= 2:
            pixels = np.rint(np.asarray(points) * (scale_x, scale_y)).astype(np.int32)
            cv2.polylines(preview, [pixels], False, color, 2, cv2.LINE_AA)
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        left = min(width - 1, max(0, round(x1 * scale_x)))
        top = min(height - 1, max(0, round(y1 * scale_y)))
        right = min(width - 1, max(0, round(x2 * scale_x)))
        bottom = min(height - 1, max(0, round(y2 * scale_y)))
        is_violation = violations is not None and detection.track_id in violations
        box_color = RED if is_violation and preview.ndim != 2 else color
        cv2.rectangle(preview, (left, top), (right, bottom), box_color, 3 if is_violation else 2)
        label = f"{detection.class_name} {detection.confidence:.0%}"
        if detection.track_id is not None:
            label = f"#{detection.track_id} {label}"
        label_y = top - 4 if top >= 54 else bottom + 14
        draw_label(preview, label, (left, min(height - 1, label_y)), 0.45)


def draw_monitor_geometry(
    preview: np.ndarray, monitor: SpatialMonitor, violations: dict[int, set[str]]
) -> None:
    height, width = preview.shape[:2]
    gray = preview.ndim == 2

    def pixels(points: Sequence[Point]) -> np.ndarray:
        scaled = np.rint(np.asarray(points) * (width, height))
        return np.clip(scaled, (0, 0), (width - 1, height - 1)).astype(np.int32)

    active_zones = {name for regions in violations.values() for name in regions}
    outlines = []
    if monitor.config.zones:
        overlay = preview.copy()
        for zone in monitor.config.zones:
            polygon = pixels(zone.points)
            color = ((240 if zone.name in active_zones else 140),) if gray else (
                RED if zone.name in active_zones else (130, 100, 45)
            )
            cv2.fillPoly(overlay, [polygon], color)
            outlines.append((zone.name, polygon, color))
        cv2.addWeighted(overlay, 0.22, preview, 0.78, 0, dst=preview)
        for name, polygon, color in outlines:
            cv2.polylines(preview, [polygon], True, color, 2, cv2.LINE_AA)
            x, y = (int(value) for value in polygon[0])
            draw_label(preview, name, (x + 4, max(14, y - 5)), 0.42)

    color = (200,) if gray else AMBER
    for line in monitor.config.lines:
        start, end = (tuple(map(int, point)) for point in pixels(line.points))
        cv2.line(preview, start, end, color, 2, cv2.LINE_AA)
        dx, dy = end[0] - start[0], end[1] - start[1]
        center = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        length = hypot(dx, dy)
        if length:
            normal = (round(-dy * 20 / length), round(dx * 20 / length))
            before = (center[0] - normal[0], center[1] - normal[1])
            after = (center[0] + normal[0], center[1] + normal[1])
            cv2.arrowedLine(preview, before, after, color, 2, cv2.LINE_AA, tipLength=0.3)
        entries, exits = monitor.line_counts[line.name]
        label = f"{line.name}  IN {entries} / OUT {exits}"
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        draw_label(preview, label, (max(0, min(center[0], width - text_width)), max(14, center[1] - 12)), 0.42)


def draw_spatial_anchors(preview: np.ndarray, anchors: dict[int, SpatialAnchors]) -> None:
    height, width = preview.shape[:2]
    gray = preview.ndim == 2
    for points in anchors.values():
        if points.zone is not None:
            x, y = points.zone
            if 0 <= x <= 1 and 0 <= y <= 1:
                pixel = (min(width - 1, round(x * width)), min(height - 1, round(y * height)))
                cv2.circle(preview, pixel, 7, (255,) if gray else (255, 235, 35), 2, cv2.LINE_AA)
        if points.line is not None:
            x, y = points.line
            if 0 <= x <= 1 and 0 <= y <= 1:
                pixel = (min(width - 1, round(x * width)), min(height - 1, round(y * height)))
                cv2.drawMarker(preview, pixel, (220,) if gray else AMBER,
                               cv2.MARKER_DIAMOND, 8, 2, cv2.LINE_AA)


def show_frames(
    frames: Iterable[np.ndarray],
    *,
    width: int | None,
    grayscale: bool,
    frame_interval: float = 0,
    detect: Callable[[np.ndarray], DetectionResult] | None = None,
    history: TrackHistory | None = None,
    monitor: SpatialMonitor | None = None,
    write_events: Callable[[list[SpatialEvent]], None] | None = None,
) -> bool:
    """Display frames and return True when the input is exhausted."""
    iterator = iter(frames)
    total_processing_time = 0.0
    try:
        frame_number = 0
        while True:
            cycle_started = perf_counter()
            frame = next(iterator, None)
            if frame is None:
                return True
            frame_number += 1
            if frame_number == 1:
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

            started = perf_counter()
            result = detect(frame) if detect is not None else None
            preview = prepare_frame(frame, width=width, grayscale=grayscale)
            violations = None
            if result is not None:
                paths = history.update(result.detections) if history is not None else {}
                if monitor is not None:
                    observation = monitor.update(result.detections, frame.shape)
                    violations = observation.violations
                    if write_events is not None:
                        write_events(observation.events)
                    draw_monitor_geometry(preview, monitor, violations)
                draw_detections(preview, frame.shape, result.detections, paths.values(), violations)
                if monitor is not None and observation.anchors:
                    draw_spatial_anchors(preview, observation.anchors)
            total_processing_time += perf_counter() - started
            fps = frame_number / max(total_processing_time, 1e-9)
            height, preview_width = preview.shape[:2]
            channels = 1 if preview.ndim == 2 else preview.shape[2]
            label = f"{preview_width}x{height} | {channels}ch | Processing {fps:.1f} FPS"
            scale = min(0.55, preview_width / 540)
            draw_label(preview, label, (5, min(20, height - 1)), scale)
            if result is not None:
                count = f"Objects: {len(result.detections)}"
                if history is not None:
                    count = f"Active: {len(paths)} | Unique: {history.unique_count}"
                status = f"{count} | Inference {result.inference_ms:.1f} ms | {result.device.upper()}"
                draw_label(preview, status, (5, min(40, height - 1)), scale)
            if violations is not None:
                entries = sum(count[0] for count in monitor.line_counts.values())
                exits = sum(count[1] for count in monitor.line_counts.values())
                status = f"IN {entries} | OUT {exits} | Violations {len(violations)} | Events {monitor.event_count}"
                draw_label(preview, status, (5, min(60, height - 1)), scale)
                if violations:
                    banner = RED if channels == 3 else (45,)
                    cv2.rectangle(preview, (0, 65), (preview_width - 1, 88), banner, -1)
                    draw_label(preview, "WARNING: RESTRICTED ZONE", (5, min(82, height - 1)), scale)
            cv2.imshow(WINDOW, preview)
            remaining = frame_interval - (perf_counter() - cycle_started)
            key = cv2.waitKey(max(1, round(remaining * 1000))) & 0xFF
            if key in (ord("q"), ord("Q")):
                return False
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
            if key in (ord("g"), ord("G")):
                grayscale = not grayscale
            if key in (ord("s"), ord("S")):
                try:
                    print(f"Saved {save_snapshot(preview)}")
                except (OSError, cv2.error) as error:
                    print(f"Snapshot failed: {error}")
    finally:
        cv2.destroyAllWindows()
