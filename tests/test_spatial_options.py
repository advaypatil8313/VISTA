from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from display import draw_spatial_anchors
from monitor_config import DEFAULT_CONFIG, INDUSTRIAL_CONFIG, Region, load_config, parse_config
from spatial import SpatialAnchors, SpatialMonitor, polygon_coverage


SHAPE = (100, 200, 3)


def detection(left, top, right, bottom, class_name="person", track_id=1):
    return SimpleNamespace(
        xyxy=(left * 200, top * 100, right * 200, bottom * 100),
        track_id=track_id, class_name=class_name, confidence=0.9,
    )


def events(monitor, box):
    return [event.event_type for event in monitor.update([box], SHAPE).events]


class SpatialOptionsTests(unittest.TestCase):
    def test_webcam_includes_phone_and_industrial_filters_it(self):
        phone = detection(0.65, 0.45, 0.75, 0.65, "cell phone")
        self.assertEqual(events(SpatialMonitor(load_config(DEFAULT_CONFIG)), phone), ["ZONE_ENTRY"])
        industrial = SpatialMonitor(load_config(INDUSTRIAL_CONFIG))
        self.assertEqual(events(industrial, phone), [])
        self.assertEqual(events(industrial, detection(0.65, 0.45, 0.75, 0.65)), ["ZONE_ENTRY"])

    def test_partially_visible_box_uses_visible_center_and_original_bottom_center(self):
        box = detection(0.66, 0.5, 0.76, 1.2)
        webcam = SpatialMonitor(replace(load_config(DEFAULT_CONFIG), show_anchors=True))
        result = webcam.update([box], SHAPE)
        self.assertEqual([event.event_type for event in result.events], ["ZONE_ENTRY"])
        self.assertAlmostEqual(result.anchors[1].zone[0], 0.71)
        self.assertEqual(result.anchors[1].zone[1], 0.75)

        industrial = SpatialMonitor(replace(load_config(INDUSTRIAL_CONFIG), show_anchors=True))
        result = industrial.update([box], SHAPE)
        self.assertEqual(result.events, [])
        self.assertEqual(result.anchors[1].zone[1], 1.2)
        self.assertEqual(len(industrial.update([detection(0.66, 0.5, 0.76, 0.8)], SHAPE).violations), 1)

    def test_concave_coverage_excludes_notch_and_sums_disconnected_intersections(self):
        u_shape = ((.1, .1), (.9, .1), (.9, .9), (.7, .9), (.7, .3), (.3, .3), (.3, .9), (.1, .9))
        for polygon in (u_shape, tuple(reversed(u_shape))):
            with self.subTest(polygon=polygon):
                self.assertEqual(polygon_coverage(polygon, (.4, .5, .6, .8)), 0)
                self.assertAlmostEqual(polygon_coverage(polygon, (.1, .5, .9, .8)), .5)
        config = replace(load_config(DEFAULT_CONFIG), zones=(Region("U", u_shape),), lines=(),
                         zone_method="box_overlap", minimum_overlap=.5, show_anchors=True)
        monitor = SpatialMonitor(config)
        self.assertEqual(events(monitor, detection(.4, .5, .6, .8)), [])
        result = monitor.update([detection(.1, .5, .9, .8)], SHAPE)
        self.assertEqual([event.event_type for event in result.events], ["ZONE_ENTRY"])
        self.assertIsNone(result.anchors[1].zone)
        self.assertIsNone(result.anchors[1].line)

    def test_overlap_visible_area_threshold_and_deduplication(self):
        zone = Region("Half", ((0.5, 0), (1, 0), (1, 1), (0.5, 1)))
        config = replace(load_config(DEFAULT_CONFIG), zones=(zone,), lines=(),
                         zone_method="box_overlap", minimum_overlap=0.5, boundary_tolerance=0.02)
        monitor = SpatialMonitor(config)
        for left, right, expected in (
            (0.3, 0.7, ["ZONE_ENTRY"]), (0.3, 0.7, []), (0.3, 0.693, []),
            (0.3, 0.67, ["ZONE_EXIT"]), (0.4, 0.5, []), (0.5, 1.2, ["ZONE_ENTRY"]),
        ):
            self.assertEqual(events(monitor, detection(left, .3, right, 1.1)), expected)
        self.assertEqual(events(SpatialMonitor(replace(config, minimum_overlap=1)),
                                detection(.5, .3, 1.2, 1.1)), ["ZONE_ENTRY"])
        self.assertEqual(events(SpatialMonitor(replace(config, minimum_overlap=0)),
                                detection(.4, .3, .5, .8)), [])

    def test_both_line_anchors_preserve_direction_and_finite_endpoints(self):
        for method, bottom, expected in (
            ("box_center", 1., ["LINE_CROSSING_IN", "LINE_CROSSING_OUT"]),
            ("bottom_center", .8, ["LINE_CROSSING_IN", "LINE_CROSSING_OUT"]),
            ("bottom_center", 1., []),
        ):
            with self.subTest(method=method, bottom=bottom):
                config = replace(load_config(DEFAULT_CONFIG), zones=(), line_anchor=method)
                monitor = SpatialMonitor(config)
                result = []
                for x in (.4, .499, .501, .49, .6, .501, .4):
                    result.extend(events(monitor, detection(x - .05, .35, x + .05, bottom)))
                self.assertEqual(result, expected)

    def test_marks_map_evaluated_anchors_to_preview_pixels(self):
        preview = np.zeros((50, 100, 3), dtype=np.uint8)
        with patch("display.cv2.circle") as circle, patch("display.cv2.drawMarker") as marker:
            draw_spatial_anchors(preview, {1: SpatialAnchors((.7, .7), (.7, 1.0))})
        self.assertEqual(circle.call_args.args[1], (70, 35))
        self.assertEqual(marker.call_args.args[1], (70, 49))

    def test_cli_applies_custom_rules_and_preserves_defaults_for_old_configs(self):
        from main import main

        self.assertEqual(parse_config("{}").line_anchor, "bottom_center")
        for bad in ({"zone_method": "area"}, {"line_anchor": "box_overlap"},
                    {"minimum_overlap": 1.2}, {"show_anchors": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_config(json.dumps(bad))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            path.write_text('{"zone_method":"box_overlap","line_anchor":"box_center","show_anchors":true}',
                            encoding="utf-8")
            with (
                patch("sys.argv", ["main.py", "--monitor", "--config", str(path)]),
                patch("detector.YoloDetector"),
                patch("main.open_capture"),
                patch("event_log.open_event_log") as log,
                patch("main.show_frames") as show,
            ):
                log.return_value.__enter__.return_value = (Path("test.csv"), lambda _: None)
                show.return_value = False
                self.assertEqual(main(), 0)
            config = show.call_args.kwargs["monitor"].config
            self.assertEqual((config.zone_method, config.line_anchor, config.show_anchors),
                             ("box_overlap", "box_center", True))

    def test_cli_mirror_flags_and_preset_defaults(self):
        from main import main

        for config, flags, expected in (
            (DEFAULT_CONFIG, [], True),
            (INDUSTRIAL_CONFIG, [], False),
            (DEFAULT_CONFIG, ["--no-mirror-webcam"], False),
            (INDUSTRIAL_CONFIG, ["--mirror-webcam"], True),
        ):
            with (
                self.subTest(config=config.name, flags=flags),
                patch("sys.argv", ["main.py", "--monitor", "--config", str(config), *flags]),
                patch("detector.YoloDetector"),
                patch("main.open_capture"),
                patch("main.read_frames") as frames,
                patch("event_log.open_event_log") as log,
                patch("main.show_frames", return_value=False),
                patch("builtins.print"),
            ):
                log.return_value.__enter__.return_value = (Path("test.csv"), lambda _: None)
                self.assertEqual(main(), 0)
                self.assertEqual(frames.call_args.kwargs, {"webcam": True, "mirror_webcam": expected})

        with patch("sys.argv", ["main.py", "--video", "test.mp4", "--mirror-webcam"]), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
