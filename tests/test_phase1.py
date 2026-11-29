from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from capture import open_capture, read_frames, read_image
from display import show_frames
from preprocessing import prepare_frame


class PhaseOneTests(unittest.TestCase):
    def test_mirroring_flips_only_webcam_frames_without_mutating_input(self):
        frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        original = frame.copy()
        for webcam, mirror, expected in (
            (True, True, original[:, ::-1]), (True, False, original), (False, True, original),
        ):
            with self.subTest(webcam=webcam, mirror=mirror), patch("builtins.print"):
                capture = Mock()
                capture.read.return_value = (True, frame)
                result = next(read_frames(capture, webcam=webcam, mirror_webcam=mirror))
                np.testing.assert_array_equal(result, expected)
                np.testing.assert_array_equal(frame, original)

    def test_resize_and_grayscale_preserve_bgr_input(self):
        frame = np.full((20, 40, 3), (0, 0, 255), dtype=np.uint8)
        self.assertEqual(prepare_frame(frame, width=10).shape, (5, 10, 3))
        gray = prepare_frame(frame, width=80, grayscale=True)
        self.assertEqual(gray.shape, (40, 80))
        np.testing.assert_array_equal(gray, np.full(gray.shape, 76, dtype=np.uint8))
        prepare_frame(frame)[:] = 0
        np.testing.assert_array_equal(frame[0, 0], [0, 0, 255])

    def test_bad_frame_and_width(self):
        with self.assertRaisesRegex(ValueError, "three channels"):
            prepare_frame(np.zeros((10, 10), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "uint8"):
            prepare_frame(np.zeros((1, 1, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "positive"):
            prepare_frame(np.zeros((1, 1, 3), dtype=np.uint8), width=0)

    def test_mp4_decodes_and_releases_at_eof(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test clip.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
            try:
                self.assertTrue(writer.isOpened())
                for value in (10, 80, 150):
                    writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
            finally:
                writer.release()

            with open_capture(path) as capture:
                frames = list(read_frames(capture, webcam=False))
            self.assertFalse(capture.isOpened())
            self.assertEqual([frame.shape for frame in frames], [(48, 64, 3)] * 3)
            self.assertGreater(frames[2].mean(), frames[0].mean())

    def test_missing_path_and_unavailable_camera(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "not found"):
                with open_capture(Path(directory) / "missing.mp4"):
                    self.fail("Missing video opened")
        with patch("capture.cv2.VideoCapture") as create_capture:
            camera = create_capture.return_value
            camera.isOpened.return_value = False
            with self.assertRaisesRegex(OSError, "webcam 0"):
                with open_capture():
                    self.fail("Unavailable camera opened")
            create_capture.assert_called_once_with(0)
            camera.release.assert_called_once()

    def test_failed_webcam_read_and_premature_video_failure(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        for webcam in (True, False):
            with self.subTest(webcam=webcam), patch("builtins.print"):
                capture = Mock()
                capture.get.return_value = 2
                capture.read.side_effect = [(True, frame), (False, None)]
                frames = read_frames(capture, webcam=webcam)
                self.assertIs(next(frames), frame)
                with self.assertRaisesRegex(OSError, "frame 2"):
                    next(frames)

    def test_preview_controls_and_snapshot(self):
        frame = np.full((48, 64, 3), 100, dtype=np.uint8)
        with (
            TemporaryDirectory() as directory,
            patch("display.SNAPSHOTS", Path(directory)),
            patch("display.cv2.namedWindow"),
            patch("display.cv2.imshow") as imshow,
            patch("display.cv2.getWindowProperty", return_value=1),
            patch("display.cv2.waitKey", side_effect=map(ord, "gsq")),
            patch("display.cv2.destroyAllWindows") as cleanup,
            patch("builtins.print"),
        ):
            self.assertFalse(show_frames([frame] * 3, width=None, grayscale=False))
            self.assertEqual([call.args[1].ndim for call in imshow.call_args_list], [3, 2, 2])
            (snapshot,) = Path(directory).glob("*.png")
            decoded = read_image(snapshot)
            self.assertEqual(decoded.shape, frame.shape)
            np.testing.assert_array_equal(decoded[:, :, 0], imshow.call_args_list[1].args[1])
            self.assertTrue(np.all(frame == 100))
            cleanup.assert_called_once()


if __name__ == "__main__":
    unittest.main()
