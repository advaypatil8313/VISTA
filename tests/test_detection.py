from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Results

from detector import Detection, YoloDetector
from display import draw_detections


class DetectionTests(unittest.TestCase):
    def test_detector_passes_original_bgr_and_returns_source_pixel_boxes(self):
        frame = np.full((40, 80, 3), (30, 60, 120), dtype=np.uint8)
        result = Results(
            frame, "test.jpg", {2: "car"},
            boxes=torch.tensor([[10, 5, 50, 30, 0.875, 2]]),
            speed={"inference": 3.5},
        )
        with (
            TemporaryDirectory() as directory,
            patch("detector.YOLO") as model,
            patch("detector.torch.cuda.is_available", return_value=False),
        ):
            weights = Path(directory) / "yolo11n.pt"
            weights.touch()
            with patch("detector.WEIGHTS", weights):
                detector = YoloDetector(confidence=0.4, imgsz=320)
            predict = model.return_value.predict
            predict.return_value = [result]
            output = detector.detect(frame)

        arguments = predict.call_args.kwargs
        self.assertIs(arguments["source"], frame)
        self.assertEqual((arguments["conf"], arguments["imgsz"], arguments["device"]), (0.4, 320, "cpu"))
        self.assertEqual(output.detections, [Detection(2, "car", 0.875, (10, 5, 50, 30))])
        self.assertEqual((output.inference_ms, output.device), (3.5, "cpu"))

    def test_explicit_cuda_reports_unavailability(self):
        with patch("detector.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                YoloDetector(device="cuda")

    def test_grayscale_preview_scales_and_clips_box_coordinates(self):
        preview = np.zeros((60, 80), dtype=np.uint8)
        detection = Detection(0, "person", 0.9, (20, 40, 200, 80))
        with patch("display.cv2.rectangle") as rectangle:
            draw_detections(preview, (120, 160, 3), [detection])
        self.assertEqual(rectangle.call_args.args[1:4], ((10, 20), (79, 40), (255, 255, 255)))


if __name__ == "__main__":
    unittest.main()
