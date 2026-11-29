from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Results

from detector import Detection, YoloDetector
from display import draw_detections
from tracker import TrackHistory


class TrackingTests(unittest.TestCase):
    def test_track_calls_bytetrack_once_per_frame_and_accepts_missing_ids(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        results = [
            Results(frame, "test.jpg", {0: "person"}, boxes=boxes, speed={"inference": 1.0})
            for boxes in (
                torch.tensor([[10, 10, 20, 30, 7, 0.875, 0]]),
                torch.tensor([[10, 10, 20, 30, 0.875, 0]]),
                torch.empty((0, 6)),
            )
        ]
        with TemporaryDirectory() as directory, patch("detector.YOLO") as model:
            weights = Path(directory) / "yolo11n.pt"
            weights.touch()
            with patch("detector.WEIGHTS", weights):
                detector = YoloDetector(device="cpu", tracking=True)
            model.return_value.track.side_effect = [[result] for result in results]
            tracked, untracked, empty = [detector.detect(frame) for _ in results]

        model.return_value.predict.assert_not_called()
        self.assertEqual(model.return_value.track.call_count, 3)
        for call in model.return_value.track.call_args_list:
            self.assertIs(call.kwargs["source"], frame)
            self.assertTrue(call.kwargs["persist"])
            self.assertEqual(call.kwargs["tracker"], "bytetrack.yaml")
        self.assertEqual(tracked.detections, [Detection(0, "person", 0.875, (10, 10, 20, 30), 7)])
        self.assertIsNone(untracked.detections[0].track_id)
        self.assertEqual(empty.detections, [])

    def test_history_bounds_and_recovers_short_loss_before_expiry(self):
        history = TrackHistory(max_points=2, stale_frames=2)
        untracked = Detection(0, "person", 0.9, (0, 0, 2, 2))
        self.assertEqual(history.update([untracked]), {})
        for x in range(3):
            detection = Detection(0, "person", 0.9, (x, 0, x + 2, 2), 5)
            active = history.update([detection])
        self.assertEqual(list(active[5]), [(2, 1), (3, 1)])
        self.assertEqual(history.update([]), {})
        self.assertEqual(list(history.update([detection])[5]), [(3, 1), (3, 1)])
        history.update([])
        history.update([])
        self.assertEqual(list(history.update([detection])[5]), [(3, 1)])
        self.assertEqual(history.unique_count, 1)
        new_source = TrackHistory()
        self.assertEqual(new_source.unique_count, 0)

    def test_trajectory_and_id_render_at_preview_scale(self):
        preview = np.zeros((60, 80), dtype=np.uint8)
        detection = Detection(0, "person", 0.9, (20, 40, 60, 80), 5)
        with patch("display.cv2.polylines") as path, patch("display.draw_label") as label:
            draw_detections(preview, (120, 160, 3), [detection], [[(20, 40), (40, 60)]])
        np.testing.assert_array_equal(path.call_args.args[1][0], [[10, 20], [20, 30]])
        self.assertEqual(label.call_args.args[1], "#5 person 90%")


if __name__ == "__main__":
    unittest.main()
