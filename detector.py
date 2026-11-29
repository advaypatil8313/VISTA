from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


WEIGHTS = Path(__file__).resolve().parent / "models" / "weights" / "yolo11n.pt"


def onnx_path(size: int) -> Path:
    return WEIGHTS.with_name(f"yolo11n_{size}_fp32.onnx")


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    track_id: int | None = None


@dataclass(frozen=True)
class DetectionResult:
    detections: list[Detection]
    inference_ms: float
    device: str


class YoloDetector:
    """Run YOLO11n. Create a fresh instance for each tracked video source."""

    def __init__(
        self, *, confidence: float = 0.25, imgsz: int = 640, device: str = "auto",
        tracking: bool = False,
    ) -> None:
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Device must be auto, cpu, or cuda")
        if device != "cpu":
            cuda_available = torch.cuda.is_available()
            if device == "cuda" and not cuda_available:
                raise RuntimeError("CUDA is unavailable. Use --device cpu or auto.")
            device = "cuda:0" if cuda_available else "cpu"
        if not WEIGHTS.is_file():
            raise OSError(f"YOLO11n weights are missing: {WEIGHTS}")

        self.device = device
        self.confidence = confidence
        self.imgsz = imgsz
        self.tracking = tracking
        self.model = YOLO(str(WEIGHTS), task="detect")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run detection on an original uint8 BGR frame and return source-pixel boxes."""
        options = dict(
            source=frame, conf=self.confidence, imgsz=self.imgsz,
            device=self.device, verbose=False, save=False,
        )
        if self.tracking:
            (result,) = self.model.track(**options, persist=True, tracker="bytetrack.yaml")
        else:
            (result,) = self.model.predict(**options)

        device = str(result.boxes.data.device)
        boxes = result.boxes.cpu()
        ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
        detections = []
        for (x1, y1, x2, y2), score, label, track_id in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), ids, strict=True
        ):
            class_id = int(label)
            detections.append(Detection(
                class_id, result.names[class_id], score, (x1, y1, x2, y2),
                None if track_id is None else int(track_id),
            ))
        return DetectionResult(detections, result.speed["inference"], device)
