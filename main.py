import argparse
from contextlib import ExitStack
from itertools import repeat
from math import isfinite
from pathlib import Path
import sys

import cv2

from capture import open_capture, read_frames, read_image
from display import show_frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview an image, video, or webcam in VISTA.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="path to a local video file")
    source.add_argument("--image", type=Path, help="path to a local image file")
    parser.add_argument("--mirror-webcam", action=argparse.BooleanOptionalAction,
                        help="mirror webcam before processing (default: preset setting, otherwise on)")
    parser.add_argument("--width", type=int, help="resize the preview to this width in pixels")
    parser.add_argument("--grayscale", action="store_true", help="start in grayscale")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detect", action="store_true", help="enable YOLO11n detection")
    mode.add_argument("--track", action="store_true", help="enable YOLO11n and ByteTrack for video")
    mode.add_argument("--monitor", action="store_true", help="enable tracking, spatial rules and CSV alerts")
    parser.add_argument("--config", type=Path, help="monitor configuration JSON (default: monitor.json)")
    parser.add_argument("--conf", type=float, help="minimum confidence (detect: 0.25, track/monitor: 0.10)")
    parser.add_argument("--imgsz", type=int, default=640, help="model input size (default: 640)")
    parser.add_argument("--backend", choices=("torch", "onnx"), default="torch",
                        help="inference backend (ONNX supports --detect)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="detection device (default: auto)")
    args = parser.parse_args()
    if args.mirror_webcam and (args.video is not None or args.image is not None):
        parser.error("--mirror-webcam requires a webcam source")
    tracking = args.track or args.monitor
    if tracking and args.image is not None:
        parser.error("--track and --monitor require a webcam or video source")
    if args.config is not None and not args.monitor:
        parser.error("--config requires --monitor")
    if args.backend == "onnx" and (not args.detect or args.imgsz not in (320, 640)):
        parser.error("--backend onnx requires --detect and --imgsz 320 or 640")
    if args.width is not None and args.width < 1:
        parser.error("--width must be positive")
    if args.conf is not None and not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")

    try:
        detect = None
        history = None
        monitor = None
        if args.monitor:
            from monitor_config import DEFAULT_CONFIG, load_config
            from spatial import SpatialMonitor

            monitor = SpatialMonitor(load_config(args.config or DEFAULT_CONFIG))
        if args.detect or tracking:
            confidence = args.conf if args.conf is not None else (0.10 if tracking else 0.25)
            if args.backend == "onnx":
                from inference import onnx_detector

                detect = onnx_detector(args.imgsz, args.device, confidence).detect
            else:
                from detector import YoloDetector

                detect = YoloDetector(
                    confidence=confidence, imgsz=args.imgsz, device=args.device, tracking=tracking,
                ).detect
        if tracking:
            from tracker import TrackHistory

            history = TrackHistory()
        if args.image is not None:
            image = read_image(args.image)
            show_frames(
                repeat(image), width=args.width, grayscale=args.grayscale,
                frame_interval=1 / 30, detect=detect,
            )
            return 0

        webcam = args.video is None
        mirror = args.mirror_webcam
        if mirror is None:
            mirror = monitor.config.mirror_webcam if monitor is not None else True
        with open_capture(args.video) as capture, ExitStack() as session:
            write_events = None
            if monitor is not None:
                from event_log import open_event_log

                path, write_events = session.enter_context(open_event_log())
                print(f"Monitoring events: {path}")
            fps = 0 if webcam else capture.get(cv2.CAP_PROP_FPS)
            interval = 1 / fps if isfinite(fps) and fps > 0 else 0
            finished = show_frames(
                read_frames(capture, webcam=webcam, mirror_webcam=mirror),
                width=args.width, grayscale=args.grayscale, frame_interval=interval, detect=detect,
                history=history, monitor=monitor, write_events=write_events,
            )
            if finished:
                print("End of video.")
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"VISTA: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
