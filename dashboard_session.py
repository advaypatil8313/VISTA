from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
import logging
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

import cv2
import numpy as np

from capture import open_capture, read_frames
from display import draw_detections, draw_monitor_geometry, draw_spatial_anchors
from event_log import open_event_log
from monitor_config import MonitorConfig
from preprocessing import prepare_frame
from spatial import SpatialEvent, SpatialMonitor
from tracker import TrackHistory

if TYPE_CHECKING:
    from detector import DetectionResult


BACKENDS = {
    "Preview": ("OpenCV",), "Detection": ("PyTorch", "ONNX Runtime"),
    "Tracking": ("PyTorch",), "Monitor": ("PyTorch",),
}
LEASE_SECONDS = 20
ACTIVE = {"Starting", "Running", "Stopping"}
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
_capture_owner = Lock()


@dataclass(frozen=True)
class Settings:
    mode: str
    backend: str
    device: str = "auto"
    confidence: float = 0.25
    size: int = 640
    camera_index: int = 0
    video: Path | None = None
    monitor: MonitorConfig | None = None
    mirror_webcam: bool = False

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS.get(self.mode, ()):
            raise ValueError("The selected backend does not support this mode.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Choose Auto, CPU or CUDA.")
        if self.size not in (320, 640) or not 0 <= self.confidence <= 1:
            raise ValueError("Use 320 or 640 input size and confidence between 0 and 1.")
        if type(self.camera_index) is not int or self.camera_index < 0:
            raise ValueError("Webcam index must be a non-negative integer.")
        if self.mode == "Monitor" and self.monitor is None:
            raise ValueError("Monitor mode requires a valid monitoring configuration.")
        if self.mode != "Monitor" and self.monitor is not None:
            raise ValueError("Monitoring configuration requires Monitor mode.")


@dataclass(frozen=True)
class Metrics:
    elapsed: float = 0
    fps: float | None = None
    latency: float | None = None
    active: int | None = None
    unique: int | None = None
    entries: int | None = None
    exits: int | None = None
    violations: int | None = None
    events: int | None = None
    device: str | None = None


@dataclass(frozen=True)
class SessionView:
    status: str
    detail: str
    selection: Settings | None
    jpeg: bytes | None
    metrics: Metrics
    recent: tuple[SpatialEvent, ...]
    history: tuple[Metrics, ...]
    event_counts: dict[str, int]
    log: Path | None

    @property
    def active(self) -> bool:
        return self.status in ACTIVE


class MonitoringSession:
    """One worker, one latest image and a browser lease renewed by Streamlit fragments."""

    def __init__(self, *, history_limit: int = 600, lease: float = LEASE_SECONDS) -> None:
        self._lock = Lock()
        self._stop = Event()
        self._worker: Thread | None = None
        self._lease = lease
        self._deadline = 0.0
        self._status = "Idle"
        self._detail = ""
        self._selection: Settings | None = None
        self._jpeg: bytes | None = None
        self._metrics = Metrics()
        self._recent: deque[SpatialEvent] = deque(maxlen=12)
        self._history: deque[Metrics] = deque(maxlen=history_limit)
        self._event_counts: Counter[str] = Counter()
        self._log: Path | None = None
        self._cached_detector = None

    def view(self, *, renew: bool = False, full: bool = False) -> SessionView:
        with self._lock:
            if renew:
                self._deadline = monotonic() + self._lease
            return SessionView(
                self._status, self._detail, self._selection, self._jpeg, self._metrics,
                tuple(self._recent), tuple(self._history) if full else (), dict(self._event_counts), self._log,
            )

    def start(self, settings: Settings, upload: tuple[str, memoryview] | None = None) -> None:
        if upload is not None and (settings.video is not None or upload[0] not in VIDEO_TYPES):
            raise ValueError("Select one supported video file.")
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("This session is already processing video.")
            if not _capture_owner.acquire(blocking=False):
                raise RuntimeError("Another dashboard session is processing video.")
            self._stop.clear()
            self._deadline = monotonic() + self._lease
            self._status, self._detail = "Starting", ""
            self._selection = settings
            self._jpeg, self._metrics, self._log = None, Metrics(), None
            self._recent.clear()
            self._history.clear()
            self._event_counts.clear()
            try:
                self._worker = Thread(target=self._run, args=(settings, upload), daemon=True, name="vista-video")
                self._worker.start()
            except RuntimeError:
                _capture_owner.release()
                self._status = "Error"
                raise

    def stop(self) -> None:
        with self._lock:
            if self._status in ACTIVE:
                self._status = "Stopping"
                self._stop.set()

    def wait(self, timeout: float) -> None:
        if self._worker is not None:
            self._worker.join(timeout)

    def _stop_reason(self) -> str:
        if self._stop.is_set():
            return "Stopped by operator."
        with self._lock:
            return "Browser disconnected or paused." if monotonic() >= self._deadline else ""

    def _detector(self, settings: Settings) -> tuple[Callable[[np.ndarray], DetectionResult] | None, str]:
        if settings.mode == "Preview":
            return None, ""
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        key = (settings.backend, settings.device, settings.size, settings.confidence)
        tracking = settings.mode in ("Tracking", "Monitor")
        if not tracking and self._cached_detector is not None and self._cached_detector[0] == key:
            return self._cached_detector[1:]
        notice = []
        if settings.backend == "ONNX Runtime":
            from inference import onnx_detector

            detect = onnx_detector(settings.size, settings.device, settings.confidence, notice=notice.append).detect
        else:
            from detector import YoloDetector

            if settings.device == "auto" and not torch.cuda.is_available():
                notice.append("CUDA is unavailable. Using PyTorch CPU.")
            detect = YoloDetector(
                confidence=settings.confidence, imgsz=settings.size, device=settings.device, tracking=tracking,
            ).detect
        message = " ".join(notice)
        if not tracking:
            self._cached_detector = key, detect, message
        return detect, message

    def _run(self, settings: Settings, upload: tuple[str, memoryview] | None) -> None:
        status, detail = "Completed", "End of video."
        try:
            with ExitStack() as resources:
                path = settings.video
                if upload is not None:
                    directory = resources.enter_context(TemporaryDirectory(prefix="vista-video-"))
                    path = Path(directory) / f"upload{upload[0]}"
                    path.write_bytes(upload[1])
                reason = self._stop_reason()
                if not reason:
                    cv2.setNumThreads(2)
                    capture = resources.enter_context(open_capture(path, camera_index=settings.camera_index))
                    detect, notice = self._detector(settings)
                    reason = self._process(capture, path is None, settings, detect, notice, resources)
                if reason:
                    status, detail = "Stopped", reason
        except Exception as error:
            # Report backend and capture errors to the UI, where the worker cannot call Streamlit.
            logging.getLogger(__name__).exception("VISTA processing failed")
            status, detail = "Error", str(error)
        finally:
            with self._lock:
                if self._history and self._history[-1] is not self._metrics:
                    self._history.append(self._metrics)
                _capture_owner.release()
                self._status, self._detail = status, detail if not self._detail else f"{detail} {self._detail}"

    def _process(self, capture, webcam, settings, detect, notice, resources: ExitStack) -> str:
        history = TrackHistory() if settings.mode in ("Tracking", "Monitor") else None
        monitor = SpatialMonitor(settings.monitor) if settings.monitor is not None else None
        if monitor is not None:
            path, write_events = resources.enter_context(open_event_log())
            with self._lock:
                self._log = path
        frame_rate = 0 if webcam else capture.get(cv2.CAP_PROP_FPS)
        interval = 1 / frame_rate if isfinite(frame_rate) and frame_rate > 0 else 0
        frames = read_frames(
            capture, webcam=webcam, camera_index=settings.camera_index,
            mirror_webcam=settings.mirror_webcam,
        )
        durations: deque[float] = deque(maxlen=30)
        session_time = monotonic()
        next_sample, next_image = session_time, session_time
        pending_image = None
        while not (reason := self._stop_reason()):
            cycle_start = perf_counter()
            frame = next(frames, None)
            if frame is None:
                if pending_image is not None:
                    self._publish_image(*pending_image)
                return ""
            if reason := self._stop_reason():
                break
            started = perf_counter()
            result = detect(frame) if detect is not None else None
            paths = history.update(result.detections) if history is not None else {}
            observation = None
            if monitor is not None:
                observation = monitor.update(result.detections, frame.shape)
                write_events(observation.events)
            now = monotonic()
            pending_image = (frame, result, paths, monitor, observation)
            if now >= next_image:
                self._publish_image(*pending_image)
                pending_image = None
                next_image = now + 1 / 6
            durations.append(perf_counter() - started)
            metrics = Metrics(
                elapsed=now - session_time, fps=len(durations) / max(sum(durations), 1e-9),
                latency=result.inference_ms if result is not None else None,
                active=len(paths) if history is not None else len(result.detections) if result is not None else None,
                unique=history.unique_count if history is not None else None,
                entries=sum(counts[0] for counts in monitor.line_counts.values()) if monitor is not None else None,
                exits=sum(counts[1] for counts in monitor.line_counts.values()) if monitor is not None else None,
                violations=len(observation.violations) if observation is not None else None,
                events=monitor.event_count if monitor is not None else None,
                device=result.device if result is not None else None,
            )
            with self._lock:
                if self._status == "Starting":
                    self._status, self._detail = "Running", notice
                self._metrics = metrics
                if observation is not None:
                    self._recent.extend(observation.events)
                    self._event_counts.update(event.event_type for event in observation.events)
                if now >= next_sample:
                    self._history.append(metrics)
                    next_sample = now + 1
            self._stop.wait(max(0, interval - (perf_counter() - cycle_start)))
        return reason

    def _publish_image(self, frame, result, paths, monitor, observation) -> None:
        width = min(frame.shape[1], 960)
        preview = prepare_frame(frame, width=width)
        violations = observation.violations if observation is not None else None
        if monitor is not None:
            draw_monitor_geometry(preview, monitor, violations)
        if result is not None:
            draw_detections(preview, frame.shape, result.detections, paths.values(), violations)
        if observation is not None and observation.anchors:
            draw_spatial_anchors(preview, observation.anchors)
        success, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if not success:
            raise OSError("Could not encode the video preview.")
        with self._lock:
            self._jpeg = encoded.tobytes()
