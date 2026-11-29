import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmark import add_speedups, compare_predictions, latency_stats, run_timings, save_report
from detector import Detection
from inference import BackendUnavailable, OnnxRunner, decode_predictions, onnx_detector, prepare_image


class BenchmarkTests(unittest.TestCase):
    def test_statistics_and_validation(self):
        stats = latency_stats([1, 2, 3, 4, 5])
        self.assertEqual((stats["mean_ms"], stats["median_ms"], stats["min_ms"], stats["max_ms"]), (3, 3, 1, 5))
        self.assertAlmostEqual(stats["p95_ms"], 4.8)
        self.assertAlmostEqual(stats["fps"], 1_000 / 3)
        for invalid in ([], [0], [-1], [float("nan")]):
            with self.subTest(samples=invalid), self.assertRaises(ValueError):
                latency_stats(invalid)

    def test_timing_excludes_warmup_and_model_input_preparation(self):
        frames = [object(), object()]
        detector = Mock()
        events = []
        detector.prepare.side_effect = lambda frame: events.append(("prepare", frame)) or frame
        detector.runner.forward.side_effect = lambda frame: events.append(("forward", frame))
        detector.detect.side_effect = lambda frame: events.append(("detect", frame))
        timestamps = iter((0, 2_000_000, 4_000_000, 10_000_000, 20_000_000, 24_000_000, 30_000_000, 38_000_000))

        def clock():
            events.append("clock")
            return next(timestamps)

        with patch("benchmark.perf_counter_ns", side_effect=clock):
            result = run_timings(detector, frames, warmup=1, iterations=2)
        self.assertEqual(events, [("detect", frames[0])] + [
            event for frame in frames for event in (
                ("prepare", frame), "clock", ("forward", frame), "clock", "clock", ("detect", frame), "clock",
            )
        ])
        self.assertEqual(result["model_only"]["mean_ms"], 3)
        self.assertEqual(result["pipeline"]["mean_ms"], 7)

    def test_speedup_baseline_and_session_serialization(self):
        def row(backend, device, latency, size=320):
            return {"backend": backend, "device": device, "imgsz": size, "precision": "FP32",
                    "timings": {key: latency_stats([latency]) for key in ("model_only", "pipeline")}}

        rows = [row("torch", "cpu", 20), row("onnx", "cpu", 9), row("onnx", "cuda", 3),
                row("onnx", "cuda", 5, size=640)]
        add_speedups(rows)
        self.assertEqual(rows[2]["timings"]["pipeline"]["speedup_vs_same_backend_cpu"], 3)
        self.assertIsNone(rows[3]["timings"]["model_only"]["speedup_vs_same_backend_cpu"])
        report = {"results": rows, "skipped": []}
        with TemporaryDirectory() as directory:
            first = save_report(report, Path(directory))
            self.assertNotEqual(first, save_report(report, Path(directory)))
            self.assertEqual(json.loads(first.read_text(encoding="utf-8")), report)

    def test_agreement_uses_counts_class_box_and_confidence(self):
        person = Detection(0, "person", 0.90, (0, 0, 50, 50))
        close = Detection(0, "person", 0.89, (0, 0, 49, 50))
        wrong_class = Detection(1, "bus", 0.90, person.xyxy)
        distant = Detection(0, "person", 0.90, (60, 60, 110, 110))
        wrong_confidence = Detection(0, "person", 0.50, person.xyxy)
        self.assertTrue(compare_predictions([[person]], [[close]])["agrees"])
        for candidate in ([], [close, close], [wrong_class], [distant], [wrong_confidence]):
            self.assertFalse(compare_predictions([[person]], [candidate])["agrees"])
        self.assertFalse(compare_predictions([[]], [[]])["agrees"])


class BackendTests(unittest.TestCase):
    def test_common_input_color_shape_and_postprocessing(self):
        frame = np.full((32, 32, 3), (0, 128, 255), dtype=np.uint8)
        prepared = prepare_image(frame, 32)
        self.assertEqual(prepared.shape, (1, 3, 32, 32))
        self.assertEqual(prepared.dtype, np.float32)
        np.testing.assert_allclose(prepared[0, :, 0, 0], [1, 128 / 255, 0])
        raw = np.array([[[10, 10, 25], [10, 10, 25], [6, 6, 4], [6, 6, 4],
                         [0.9, 0.8, 0.02], [0.01, 0.01, 0.2]]], dtype=np.float32)
        boxes = decode_predictions(raw, frame.shape, 32, {0: "person", 1: "bus"}, 0.25)
        self.assertEqual([(box.class_name, box.xyxy) for box in boxes], [("person", (7, 7, 13, 13))])
        with self.assertRaisesRegex(ValueError, "output shape"):
            decode_predictions(raw[:, :4], frame.shape, 32, {0: "person"}, 0.25)

    def test_strict_cuda_rejects_cpu_provider_and_auto_can_fall_back(self):
        runner = OnnxRunner.__new__(OnnxRunner)
        runner.device, runner.threads, runner.path = "cuda", 4, Path("test.onnx")
        with patch("inference.ort.InferenceSession") as session:
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(BackendUnavailable, "requested|Requested"):
                runner._open_session()
        cpu = Mock()
        with (
            patch("inference.torch.cuda.is_available", return_value=True),
            patch("inference.OnnxRunner", side_effect=[BackendUnavailable("test"), cpu]) as configure,
            patch("builtins.print"),
        ):
            self.assertIs(onnx_detector(320, "auto", 0.25).runner, cpu)
            self.assertEqual([call.args[1] for call in configure.call_args_list], ["cuda", "cpu"])


if __name__ == "__main__":
    unittest.main()
