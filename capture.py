from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


@contextmanager
def open_capture(source: Path | None = None, *, camera_index: int = 0) -> Iterator[cv2.VideoCapture]:
    """Open a video file or the selected webcam."""
    if source is not None and not source.is_file():
        raise OSError(f"Video file not found: {source}")

    capture = cv2.VideoCapture(camera_index if source is None else str(source))
    try:
        if not capture.isOpened():
            target = f"webcam {camera_index}" if source is None else str(source)
            raise OSError(f"Could not open {target}")
        if source is None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        yield capture
    finally:
        capture.release()


def read_frames(
    capture: cv2.VideoCapture, *, webcam: bool, camera_index: int = 0, mirror_webcam: bool = False,
) -> Iterator[np.ndarray]:
    """Yield BGR frames in their processing orientation and stop at recorded EOF."""
    expected_frames = 0 if webcam else capture.get(cv2.CAP_PROP_FRAME_COUNT)
    frames_read = 0
    while True:
        success, frame = capture.read()
        if not success or frame is None or frame.size == 0:
            if webcam or frames_read == 0 or frames_read < expected_frames:
                source = f"webcam {camera_index}" if webcam else "video"
                raise OSError(f"Could not read frame {frames_read + 1} from {source}")
            return
        if webcam and frames_read == 0:
            height, width = frame.shape[:2]
            print(f"Webcam {camera_index} requested 640x480. Captured {width}x{height}.")
        frames_read += 1
        yield cv2.flip(frame, 1) if webcam and mirror_webcam else frame


def read_image(path: Path) -> np.ndarray:
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if encoded.size:
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is not None:
            return frame
    raise OSError(f"Could not decode image: {path}")
