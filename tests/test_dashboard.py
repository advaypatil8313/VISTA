from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from dashboard_data import RELEASE_RESULTS, event_csv, filter_events, load_benchmark, load_events
from dashboard_session import MonitoringSession, Settings
from detector import Detection, DetectionResult
from monitor_config import DEFAULT_CONFIG, MonitorConfig, load_config, parse_config


APP = Path(__file__).resolve().parents[1] / "app.py"
FRAME = np.zeros((32, 48, 3), dtype=np.uint8)


class DashboardSettingsTests(unittest.TestCase):
    def test_mode_backend_and_config_validation(self):
        for mode in ("Tracking", "Monitor", "Preview"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "backend"):
                Settings(mode, "ONNX Runtime")
        with self.assertRaisesRegex(ValueError, "configuration"):
            Settings("Monitor", "PyTorch")
        with self.assertRaisesRegex(ValueError, "confidence"):
            Settings("Detection", "ONNX Runtime", confidence=float("nan"))
        self.assertEqual(Settings("Detection", "ONNX Runtime", "cuda", size=320).device, "cuda")
        self.assertEqual(Settings("Preview", "OpenCV").camera_index, 0)
        self.assertEqual(parse_config('{"classes":["Person"]}').classes, {"person"})
        with self.assertRaisesRegex(ValueError, "boundary_tolerance"):
            parse_config('{"boundary_tolerance": 2}')


class SessionTests(unittest.TestCase):
    def test_mirrored_webcam_feeds_detector_spatial_rules_and_preview(self):
        class Camera:
            def __init__(self):
                self.index = 0

            def read(self):
                x = (72, 32)[self.index]
                self.index += 1
                frame = np.zeros((80, 100, 3), dtype=np.uint8)
                frame[40, x] = 255
                return True, frame

        worker = MonitoringSession()
        seen = []

        def detect(frame):
            x = int(np.argmax(frame[40, :, 0]))
            seen.append(x)
            if len(seen) == 2:
                worker.stop()
            return DetectionResult([Detection(0, "person", .9, (x - 5, 25, x + 5, 55), 1)], 1, "cpu")

        config = load_config(DEFAULT_CONFIG)
        with (
            patch("dashboard_session.open_capture") as capture,
            patch.object(worker, "_detector", return_value=(detect, "")),
            patch.object(worker, "_publish_image", wraps=worker._publish_image) as publish,
            patch("dashboard_session.open_event_log") as log,
        ):
            capture.return_value.__enter__.return_value = Camera()
            log.return_value.__enter__.return_value = Path("events.csv"), Mock()
            worker.start(Settings("Monitor", "PyTorch", monitor=config, mirror_webcam=True))
            worker.wait(4)

        self.assertEqual(seen, [27, 67])
        self.assertEqual(int(np.argmax(publish.call_args_list[0].args[0][40, :, 0])), 27)
        view = worker.view()
        self.assertEqual((view.status, view.metrics.entries, view.metrics.exits), ("Stopped", 1, 0))
        self.assertIn("ZONE_ENTRY", {event.event_type for event in view.recent})

    def test_eof_releases_upload_and_bounds_history(self):
        paths = []

        @contextmanager
        def capture(path, *, camera_index):
            paths.append(path)
            self.assertEqual(path.read_bytes(), b"fixture")
            yield Mock(get=Mock(return_value=120))

        session = MonitoringSession(history_limit=1)
        with patch("dashboard_session.open_capture", capture), patch(
            "dashboard_session.read_frames", return_value=iter([FRAME] * 4),
        ):
            session.start(Settings("Preview", "OpenCV"), (".mp4", memoryview(b"fixture")))
            session.wait(4)
        result = session.view(full=True)
        self.assertEqual(result.status, "Completed")
        self.assertFalse(paths[0].exists())
        self.assertEqual(len(result.history), 1)
        self.assertEqual(result.jpeg[:2], b"\xff\xd8")
        self.assertIsNone(result.metrics.latency)

    def test_stop_and_exclusive_source_ownership(self):
        reading = Event()
        closed = Event()

        @contextmanager
        def capture(path, *, camera_index):
            self.assertEqual(camera_index, 2)
            try:
                yield Mock()
            finally:
                closed.set()

        def frames(*args, **kwargs):
            while True:
                reading.set()
                yield FRAME

        session = MonitoringSession()
        settings = Settings("Preview", "OpenCV", camera_index=2)
        with patch("dashboard_session.open_capture", capture), patch("dashboard_session.read_frames", frames):
            session.start(settings)
            try:
                self.assertTrue(reading.wait(3))
                with self.assertRaisesRegex(RuntimeError, "Another"):
                    MonitoringSession().start(settings)
            finally:
                session.stop()
                session.wait(3)
        self.assertTrue(closed.is_set())
        self.assertEqual(session.view().status, "Stopped")
        self.assertIn("operator", session.view().detail)

    def test_disconnected_browser_releases_source(self):
        session = MonitoringSession(lease=0.05)

        def frames(*args, **kwargs):
            while True:
                yield FRAME

        with (
            patch("dashboard_session.open_capture") as open_capture,
            patch("dashboard_session.read_frames", frames),
        ):
            session.start(Settings("Preview", "OpenCV"))
            session.wait(3)
        self.assertEqual(session.view().status, "Stopped")
        self.assertIn("disconnected", session.view().detail)
        open_capture.return_value.__exit__.assert_called_once()

    def test_missing_file_reports_error_and_allows_restart(self):
        session = MonitoringSession()
        with TemporaryDirectory() as directory, self.assertLogs("dashboard_session", level="ERROR"):
            settings = Settings("Preview", "OpenCV", video=Path(directory) / "missing.mp4")
            for _ in range(2):
                session.start(settings)
                session.wait(3)
                self.assertEqual(session.view().status, "Error")
                self.assertIn("Video file not found", session.view().detail)

    def test_tracking_history_and_session_ids_reset_on_each_start(self):
        session = MonitoringSession()
        settings = Settings("Monitor", "PyTorch", monitor=MonitorConfig(frozenset(), 0.01, 30, (), ()))
        with (
            TemporaryDirectory() as directory,
            patch("dashboard_session.open_capture"),
            patch("dashboard_session.read_frames", side_effect=[iter([FRAME]), iter([FRAME])]),
            patch.object(session, "_detector") as detector,
            patch("dashboard_session.open_event_log") as log,
        ):
            log.return_value.__enter__.return_value = (Path(directory) / "events.csv", Mock())
            for track in (1, 8):
                result = DetectionResult([Detection(0, "person", 0.95, (3, 4, 12, 20), track)], 2.0, "cpu")
                detector.return_value = (Mock(return_value=result), "")
                session.start(settings)
                session.wait(3)
                view = session.view(full=True)
                self.assertEqual((view.status, view.metrics.unique, view.metrics.active), ("Completed", 1, 1))
                self.assertEqual(view.metrics.events, 0)
                detector.return_value[0].assert_called_once()


class DashboardDataTests(unittest.TestCase):
    def test_load_benchmark_and_reject_invalid_or_missing_files(self):
        stats = {"mean_ms": 2.0, "median_ms": 2.0, "p95_ms": 3.0, "fps": 500}
        row = {"backend": "torch", "imgsz": 320, "execution": "cpu",
               "timings": {"model_only": stats, "pipeline": stats}}
        report = {"results": [row]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            with self.assertRaises(ValueError):
                load_benchmark(path)
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(load_benchmark(path), report)
            path.write_text('{"results":[{"backend":"bad"}]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "backend"):
                load_benchmark(path)

    def test_event_parser_and_filters(self):
        template = {"timestamp": "2026-11-29T10:00:00+00:00", "frame_number": 1, "track_id": 2,
                    "object_class": "person", "event_type": "ZONE_ENTRY", "region": "Test", "confidence": 0.8}
        other = {**template, "event_type": "ZONE_EXIT", "track_id": 3}
        damaged = {**other, "timestamp": "not a date"}
        car = {**template, "object_class": "car"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            path.write_text(event_csv([template, other, damaged, car]), encoding="utf-8")
            rows, skipped = load_events(path)
            self.assertEqual((len(rows), skipped), (3, 1))
            self.assertEqual([row["track_id"] for row in filter_events(rows, [], ["person"], None)], [2, 3])
            self.assertEqual(len(filter_events(rows, ["ZONE_ENTRY"], ["person"], 2)), 1)
            path.write_text(event_csv([]), encoding="utf-8")
            self.assertEqual(load_events(path), ([], 0))


class DashboardPageTests(unittest.TestCase):
    def test_saved_benchmark_and_event_downloads_are_offered(self):
        baseline = RELEASE_RESULTS / "yolo11n-fp32-laptop.json"
        self.assertEqual(len(load_benchmark(baseline)["results"]), 8)
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        with patch("dashboard_data.local_files", side_effect=[[], [baseline]]):
            app.radio[0].set_value("Benchmarks").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.get("download_button")[0].proto.label, "Download benchmark JSON")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            path.write_text(event_csv([{
                "timestamp": "2026-11-29T10:00:00+00:00", "frame_number": 1, "track_id": 2,
                "object_class": "person", "event_type": "ZONE_ENTRY", "region": "Zone", "confidence": 0.8,
            }]), encoding="utf-8")
            with patch("dashboard_data.local_files", return_value=[path]):
                app.radio[0].set_value("Event History").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.get("download_button")[0].proto.label, "Download filtered CSV")

    def test_monitor_settings_apply_preset_class_and_geometry_controls(self):
        app = AppTest.from_string(
            'import streamlit as st\nfrom app import monitor_settings\n'
            'st.session_state["monitor_config"] = monitor_settings(False)\n',
            default_timeout=15,
        ).run()
        self.assertFalse(app.exception)
        config = app.session_state["monitor_config"]
        self.assertEqual((config.classes, config.zone_method, config.line_anchor),
                         (frozenset(), "box_center", "box_center"))
        self.assertTrue(config.mirror_webcam)

        app.selectbox(key="zone_method_Webcam").set_value("box_overlap").run()
        app.number_input(key="minimum_overlap_Webcam").set_value(.4)
        app.checkbox(key="show_anchors_Webcam").check()
        app.checkbox(key="all_classes_Webcam").uncheck().run()
        app.text_input(key="monitor_classes_Webcam").set_value("cell phone").run()
        config = app.session_state["monitor_config"]
        self.assertEqual((config.classes, config.zone_method, config.minimum_overlap, config.show_anchors),
                         (frozenset({"cell phone"}), "box_overlap", .4, True))

        next(widget for widget in app.selectbox if widget.label == "Monitoring preset").set_value("Industrial").run()
        config = app.session_state["monitor_config"]
        self.assertEqual((config.classes, config.zone_method, config.line_anchor),
                         (frozenset({"person"}), "bottom_center", "bottom_center"))
        self.assertFalse(config.mirror_webcam)
        app.checkbox(key="monitor_mirror_Industrial_True").check().run()
        self.assertTrue(app.session_state["monitor_config"].mirror_webcam)

    def test_recorded_video_disables_dashboard_mirror(self):
        app = AppTest.from_string(
            'import streamlit as st\nfrom app import monitor_settings\n'
            'st.session_state["monitor_config"] = monitor_settings(False, webcam=False)\n',
        ).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.checkbox(key="monitor_mirror_Webcam_False").disabled)
        self.assertFalse(app.session_state["monitor_config"].mirror_webcam)

    def test_default_page_and_empty_analytics_and_file_pages(self):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value, "Live Monitoring")
        self.assertEqual(app.subheader[0].value, "Live Monitoring")
        self.assertTrue(next(button for button in app.button if button.label == "Stop").disabled)
        for page, message in (
            ("Analytics", "Start a session"), ("Event History", "No monitoring session"),
            ("Benchmarks", "No saved benchmark"),
        ):
            with self.subTest(page=page), patch("dashboard_data.local_files", return_value=[]):
                app.radio[0].set_value(page).run()
                self.assertFalse(app.exception)
                self.assertIn(message, app.info[0].value)


if __name__ == "__main__":
    unittest.main()
