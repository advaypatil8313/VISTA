import cv2
import numpy as np


def prepare_frame(
    frame: np.ndarray, *, width: int | None = None, grayscale: bool = False
) -> np.ndarray:
    """Create a preview from a uint8 BGR frame without modifying the input."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("Expected a non-empty BGR frame with three channels")
    if frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR frame")
    if width is not None and width < 1:
        raise ValueError("Preview width must be positive")

    source_height, source_width = frame.shape[:2]
    if width is not None and width != source_width:
        height = max(1, round(source_height * width / source_width))
        interpolation = cv2.INTER_AREA if width < source_width else cv2.INTER_LINEAR
        preview = cv2.resize(frame, (width, height), interpolation=interpolation)
    else:
        preview = frame.copy()

    if grayscale:
        preview = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    return preview
