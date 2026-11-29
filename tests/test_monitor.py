import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from detector import Detection, DetectionResult
from display import show_frames
from event_log import open_event_log
from monitor_config import DEFAULT_CONFIG, MonitorConfig, Region, load_config
from spatial import SpatialMonitor


SHAPE = (100, 200, 3)
ZONE = Region("Restricted", ((0.3, 0.3), (0.7, 0.3), (0.7, 0.8), (0.3, 0.8)))
LINE = Region("Gate", ((0.5, 0.8), (0.5, 0.2)))
CONFIG = MonitorConfig(frozenset({"person"}), 0.02, 3, (ZONE,), (LINE,))


def detection(x, y, track_id=1, class_name="person", shape=SHAPE):
    height, width = shape[:2]
    return Detection(0, class_name, 0.9, (x * width - 5, 0, x * width + 5, y * height), track_id)


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.monitor = SpatialMonitor(CONFIG)

    def visit(self, x, y, track_id=1):
        return self.monitor.update([detection(x, y, track_id)], SHAPE)

    def test_polygon_inside_outside_boundary_and_continued_presence(self):
        self.assertEqual(self.visit(0.2, 0.5).events, [])
        self.assertEqual(self.visit(0.3, 0.5).violations, {})
        self.assertEqual(self.visit(0.31, 0.5).events, [])
        entered = self.visit(0.4, 0.5)
        self.assertEqual([event.event_type for event in entered.events], ["ZONE_ENTRY"])
        self.assertEqual(entered.violations, {1: {"Restricted"}})
        self.assertEqual(self.visit(0.4, 0.5).events, [])
        self.assertEqual(self.visit(0.29, 0.5).violations, {1: {"Restricted"}})
        exited = self.visit(0.2, 0.5)
        self.assertEqual([event.event_type for event in exited.events], ["ZONE_EXIT"])
        self.assertEqual(exited.violations, {})

    def test_direction_and_repeated_legitimate_crossings(self):
        self.visit(0.4, 0.5)
        for x, kind in [(0.6, "IN"), (0.4, "OUT"), (0.6, "IN")]:
            events = self.visit(x, 0.5).events
            self.assertEqual([event.event_type for event in events], [f"LINE_CROSSING_{kind}"])
        self.assertEqual(self.monitor.line_counts, {"Gate": (2, 1)})

    def test_line_extension_and_endpoint(self):
        self.visit(0.4, 0.1)
        self.assertEqual(self.visit(0.6, 0.1).events, [])
        self.visit(0.6, 0.2)
        self.assertEqual([e.event_type for e in self.visit(0.4, 0.2).events], ["LINE_CROSSING_OUT"])
        self.assertEqual(self.monitor.line_counts, {"Gate": (0, 1)})

    def test_jitter_stationary_and_exact_line_contact(self):
        self.visit(0.4, 0.5)
        for x in (0.49, 0.5, 0.51, 0.49, 0.5, 0.5):
            self.assertEqual(self.visit(x, 0.5).events, [])
        self.assertEqual([e.event_type for e in self.visit(0.6, 0.5).events], ["LINE_CROSSING_IN"])
        for x in (0.6, 0.5, 0.49, 0.51, 0.6):
            self.assertEqual(self.visit(x, 0.5).events, [])
        self.assertEqual(self.monitor.line_counts, {"Gate": (1, 0)})

    def test_crossing_follows_observed_path_in_the_deadband(self):
        self.visit(0.4, 0.1)
        for x, y in ((0.49, 0.1), (0.51, 0.1), (0.51, 0.25), (0.6, 0.25)):
            self.visit(x, y)
        self.assertEqual(self.monitor.line_counts, {"Gate": (0, 0)})
        self.visit(0.5, 0.25)
        self.visit(0.5, 0.1)
        self.visit(0.4, 0.1)
        self.assertEqual(self.monitor.line_counts, {"Gate": (0, 1)})

    def test_missing_ids_class_filter_and_multiple_tracks(self):
        output = self.monitor.update([
            detection(0.4, 0.5, None), detection(0.4, 0.5, 1),
            detection(0.4, 0.5, 1), detection(0.4, 0.5, 2, "car"),
            detection(0.4, 0.5, 3, "Person"),
        ], SHAPE)
        self.assertEqual(set(output.violations), {1, 3})
        self.assertEqual([event.track_id for event in output.events], [1, 3])

    def test_tracking_gap_preserves_zone_but_breaks_line_path(self):
        self.assertEqual(len(self.visit(0.4, 0.5).events), 1)
        missing = self.monitor.update([], SHAPE)
        self.assertEqual((missing.violations, missing.events), ({}, []))
        reappeared = self.visit(0.6, 0.5)
        self.assertEqual(reappeared.violations, {1: {"Restricted"}})
        self.assertEqual(reappeared.events, [])
        self.assertEqual(self.monitor.line_counts, {"Gate": (0, 0)})

    def test_stale_cleanup_and_new_session(self):
        self.visit(0.4, 0.5)
        for _ in range(CONFIG.stale_frames):
            self.assertEqual(self.monitor.update([], SHAPE).events, [])
        self.assertEqual(self.monitor._tracks, {})
        self.assertEqual([e.event_type for e in self.visit(0.4, 0.5).events], ["ZONE_ENTRY"])
        fresh = SpatialMonitor(CONFIG)
        self.assertEqual((fresh.frame_number, fresh.event_count, fresh.line_counts), (0, 0, {"Gate": (0, 0)}))
        self.assertEqual(fresh.update([], SHAPE).violations, {})

    def test_normalized_bottom_center_across_resolutions(self):
        for shape in ((100, 200, 3), (1080, 1920, 3), (1920, 1080, 3)):
            monitor = SpatialMonitor(CONFIG)
            with self.subTest(shape=shape):
                first = monitor.update([detection(0.4, 0.5, shape=shape)], shape)
                second = monitor.update([detection(0.6, 0.5, shape=shape)], shape)
                self.assertEqual([e.event_type for e in first.events], ["ZONE_ENTRY"])
                self.assertEqual([e.event_type for e in second.events], ["LINE_CROSSING_IN"])

    def test_preview_calls_detection_once_and_writes_monitor_events(self):
        frames = [np.zeros(SHAPE, dtype=np.uint8) for _ in range(2)]
        detect = Mock(side_effect=[
            DetectionResult([detection(0.4, 0.5)], 1, "cpu"),
            DetectionResult([detection(0.6, 0.5)], 1, "cpu"),
        ])
        write = Mock()
        with patch.multiple("display.cv2", namedWindow=Mock(), imshow=Mock(), destroyAllWindows=Mock(),
                            waitKey=Mock(return_value=-1), getWindowProperty=Mock(return_value=1)):
            self.assertTrue(show_frames(
                frames, width=150, grayscale=True, detect=detect, monitor=self.monitor, write_events=write,
            ))
        self.assertEqual(detect.call_count, len(frames))
        self.assertIs(detect.call_args_list[0].args[0], frames[0])
        self.assertEqual([call.args[0][0].event_type for call in write.call_args_list], [
            "ZONE_ENTRY", "LINE_CROSSING_IN",
        ])


class ConfigurationAndLogTests(unittest.TestCase):
    def test_default_config_and_individually_disabled_features(self):
        self.assertTrue(load_config(DEFAULT_CONFIG).zones)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            path.write_text(json.dumps({
                "classes": [" Person "],
                "zones": [{"name": "Off", "enabled": False, "points": [[0, 0], [0, 1], [1, 1]]}],
                "lines": [{"name": "Gate", "points": [[0, 0], [1, 1]]}],
            }))
            config = load_config(path)
        self.assertEqual(config.classes, {"person"})
        self.assertEqual(config.zones, ())
        self.assertEqual(len(config.lines), 1)

    def test_invalid_configuration(self):
        invalid = [
            "{", '{"boundary_tolerance": NaN}', '{"stale_frames": true}', '{"classes": [" "]}',
            '{"lines": [{"name": "a", "points": [[0, 0], [0, 0]]}]}',
            '{"lines": [{"name": "a", "points": [[0, 0], [1.1, 1]]}]}',
            '{"zones": [{"name":"a", "points": [[0, 0], [1, 1], [1, 0], [0, 1]]}]}',
            '{"zones": [{"name":"a", "points": [[0, 0], [1, 0], [0.5, 0], [0, 1]]}]}',
            '{"lines": [{"name":"Same", "points": [[0, 0], [1, 1]]},'
            ' {"name":"same", "points": [[0, 1], [1, 0]]}]}',
            '{"zone": []}',
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            with self.assertRaisesRegex(ValueError, "Monitor config"):
                load_config(path)
            for content in invalid:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaisesRegex(ValueError, "Monitor config"):
                        load_config(path)

    def test_session_csv_rows_and_unique_paths(self):
        monitor = SpatialMonitor(CONFIG)
        events = monitor.update([detection(0.4, 0.5)], SHAPE).events
        with TemporaryDirectory() as directory:
            with open_event_log(Path(directory)) as (first, write):
                write(events)
                write([replace(events[0], confidence=None)])
            with open_event_log(Path(directory)) as (second, _):
                pass
            self.assertNotEqual(first, second)
            with first.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            with second.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])
        self.assertIsNotNone(datetime.fromisoformat(rows[0].pop("timestamp")).tzinfo)
        self.assertEqual(rows[0], {"frame_number": "1", "track_id": "1", "object_class": "person",
                                  "event_type": "ZONE_ENTRY", "region": "Restricted", "confidence": "0.9"})
        self.assertEqual(rows[1]["confidence"], "")
