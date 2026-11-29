import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns
from uuid import uuid4

import cv2
import numpy as np
import onnxruntime as ort
import psutil
import torch

from capture import open_capture, read_frames, read_image
from detector import Detection, WEIGHTS
from inference import BackendUnavailable, FrameDetector, OnnxRunner, TorchRunner


OUTPUTS = Path(__file__).resolve().parent / "outputs" / "benchmarks"
IOU_TOLERANCE = 0.95
CONFIDENCE_TOLERANCE = 0.02


def latency_stats(samples: list[float]) -> dict[str, float]:
    values = np.asarray(samples, dtype=np.float64)
    if not values.size or np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Expected positive finite latency samples")
    mean = float(values.mean())
    return {
        "mean_ms": mean, "median_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()), "max_ms": float(values.max()), "fps": 1_000 / mean,
    }


def run_timings(detector: FrameDetector, frames: list[np.ndarray], warmup: int, iterations: int) -> dict:
    for index in range(warmup):
        detector.detect(frames[index % len(frames)])
    model, pipeline = [], []
    for index in range(iterations):
        frame = frames[index % len(frames)]
        prepared = detector.prepare(frame)
        started = perf_counter_ns()
        detector.runner.forward(prepared)
        model.append((perf_counter_ns() - started) / 1e6)

        started = perf_counter_ns()
        detector.detect(frame)
        pipeline.append((perf_counter_ns() - started) / 1e6)
    return {"model_only": latency_stats(model), "pipeline": latency_stats(pipeline)}


def box_iou(first: Detection, second: Detection) -> float:
    x1, y1, x2, y2 = first.xyxy
    u1, v1, u2, v2 = second.xyxy
    overlap = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - overlap
    return overlap / union if union > 0 else 0.0


def compare_predictions(reference: list[list[Detection]], candidate: list[list[Detection]]) -> dict:
    count_matches = class_matches = matched_boxes = 0
    ious, confidence_deltas = [], []
    for expected, actual in zip(reference, candidate, strict=True):
        count_matches += len(expected) == len(actual)
        class_matches += Counter(box.class_name for box in expected) == Counter(box.class_name for box in actual)
        unused = set(range(len(actual)))
        for box in sorted(expected, key=lambda item: -item.confidence):
            compatible = [index for index in sorted(unused) if actual[index].class_name == box.class_name]
            if not compatible:
                continue
            best = max(compatible, key=lambda index: box_iou(box, actual[index]))
            unused.remove(best)
            iou = box_iou(box, actual[best])
            delta = abs(box.confidence - actual[best].confidence)
            ious.append(iou)
            confidence_deltas.append(delta)
            matched_boxes += iou >= IOU_TOLERANCE and delta <= CONFIDENCE_TOLERANCE
    reference_count = sum(map(len, reference))
    candidate_count = sum(map(len, candidate))
    return {
        "frames": len(reference), "count_match_frames": count_matches, "class_match_frames": class_matches,
        "reference_detections": reference_count, "candidate_detections": candidate_count,
        "matched_within_tolerance": matched_boxes, "min_matched_iou": min(ious, default=None),
        "max_matched_confidence_delta": max(confidence_deltas, default=None),
        "min_iou_threshold": IOU_TOLERANCE, "max_confidence_delta_threshold": CONFIDENCE_TOLERANCE,
        "agrees": bool(reference_count) and matched_boxes == reference_count == candidate_count
        and count_matches == class_matches == len(reference),
    }


def sample_input(image: Path | None, video: Path | None, frame_count: int) -> list[np.ndarray]:
    if image is not None:
        return [read_image(image)]
    frames = []
    with open_capture(video) as capture:
        for frame in read_frames(capture, webcam=False):
            frames.append(frame)
            if len(frames) == frame_count:
                break
    return frames


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def gpu_info() -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True, timeout=10, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def memory_snapshot(device: str) -> dict:
    result = {
        "system_ram_available_bytes": psutil.virtual_memory().available,
        "process_rss_bytes": psutil.Process().memory_info().rss,
    }
    if device == "cuda":
        free, total = torch.cuda.mem_get_info(0)
        result.update(gpu_device_free_bytes=free, gpu_device_total_bytes=total)
    return result


def backend_runner(backend: str, device: str, size: int, threads: int):
    if backend == "torch":
        return TorchRunner(device)
    return OnnxRunner(size, device, threads)


def add_speedups(rows: list[dict]) -> None:
    baselines = {
        (row["backend"], row["imgsz"], row["precision"]): row for row in rows if row["device"] == "cpu"
    }
    for row in rows:
        baseline = baselines.get((row["backend"], row["imgsz"], row["precision"]))
        for boundary in ("model_only", "pipeline"):
            stats = row["timings"][boundary]
            stats["speedup_vs_same_backend_cpu"] = (
                baseline["timings"][boundary]["mean_ms"] / stats["mean_ms"] if baseline else None
            )


def save_report(report: dict, directory: Path = OUTPUTS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"benchmark_{stamp}_{uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def print_table(rows: list[dict]) -> None:
    print(f"{'Backend':<7} {'Actual device':<15} {'Size':>4} {'Model ms':>9} {'Pipe ms':>9} {'P95 ms':>9} {'Pipe FPS':>9} {'vs CPU':>8}")
    for row in rows:
        model = row["timings"]["model_only"]
        pipeline = row["timings"]["pipeline"]
        speedup = pipeline["speedup_vs_same_backend_cpu"]
        speed_text = f"{speedup:.2f}x" if speedup is not None else "-"
        print(f"{row['backend']:<7} {row['execution']:<15} {row['imgsz']:>4} {model['mean_ms']:>9.2f} "
              f"{pipeline['mean_ms']:>9.2f} {pipeline['p95_ms']:>9.2f} {pipeline['fps']:>9.1f} {speed_text:>8}")


def benchmark(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    frames = sample_input(args.image, args.video, args.frames)
    backends = ("torch", "onnx") if args.backend == "all" else (args.backend,)
    devices = ("cpu", "cuda") if args.device == "all" else (args.device,)
    rows, skipped, agreement = [], [], []
    for size in dict.fromkeys(args.imgsz):
        predictions = {}
        for backend in backends:
            for device in devices:
                try:
                    runner = backend_runner(backend, device, size, args.threads)
                except BackendUnavailable as error:
                    message = f"{backend} {device} {size}: {error}"
                    print(f"Skipped {message}")
                    skipped.append(message)
                    continue
                detector = FrameDetector(runner, size, args.conf)
                before = memory_snapshot(device)
                timings = run_timings(detector, frames, args.warmup, args.iterations)
                after = memory_snapshot(device)
                provider_details = {}
                if backend == "onnx":
                    provider_details = {
                        "session_providers": runner.session.get_providers(),
                        "profiled_kernel_provider_counts": runner.kernel_providers,
                    }
                rows.append({
                    "model": WEIGHTS.stem, "backend": backend, "device": device, "execution": runner.label,
                    "imgsz": size, "precision": "FP32", "warmup": args.warmup, "iterations": args.iterations,
                    "timings": timings, "memory_bytes": {"before": before, "after": after},
                    **provider_details,
                })
                predictions[backend, device] = [detector.detect(frame).detections for frame in frames]
                del detector, runner
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

        for device in devices:
            reference = predictions.get(("torch", device))
            candidate = predictions.get(("onnx", device))
            if reference is not None and candidate is not None:
                agreement.append({"device": device, "imgsz": size, **compare_predictions(reference, candidate)})

    add_speedups(rows)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input": {
            "source": str((args.image or args.video).resolve()), "frame_count": len(frames),
            "selection": "image or first N sequential decoded frames, tiled from frame zero",
            "decoded_frame_shapes": [frame.shape for frame in frames],
            "decoded_frame_sha256": [hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames],
        },
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "settings": {"confidence": args.conf, "nms_iou": 0.7, "cpu_threads": args.threads, "batch": 1,
                     "tf32": False},
        "measurement_scope": {
            "model_only": "Synchronized forward with resident input and output, excluding host transfers and NMS.",
            "pipeline": "Decoded BGR frame through letterbox, transfers, synchronized forward, and CPU NMS/boxes.",
            "memory": "Process RSS and system available RAM snapshots. GPU free memory is device-wide. No peaks.",
        },
        "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "versions": {name: version(name) for name in (
                "torch", "torchvision", "ultralytics", "onnx", "onnxruntime-gpu", "numpy", "opencv-python", "psutil",
            )},
            "ort_available_providers": ort.get_available_providers(), "torch_cuda": torch.version.cuda,
            "torch_cudnn": torch.backends.cudnn.version(), "cpu": cpu_name(),
            "logical_cpu_count": psutil.cpu_count(), "total_ram_bytes": psutil.virtual_memory().total,
            "nvidia_smi_name_driver_memory": gpu_info(),
        },
        "results": rows, "agreement": agreement, "skipped": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FP32 YOLO11n on decoded inputs.")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--image", type=Path)
    sources.add_argument("--video", type=Path)
    parser.add_argument("--backend", choices=("all", "torch", "onnx"), default="all")
    parser.add_argument("--device", choices=("all", "cpu", "cuda"), default="all")
    parser.add_argument("--imgsz", nargs="+", type=int, choices=(320, 640), default=[320, 640])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--frames", type=int, default=8, help="number of initial video frames to sample")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if args.warmup < 0 or min(args.iterations, args.frames, args.threads) < 1 or not 0 <= args.conf <= 1:
        parser.error("warmup must be non-negative, other counts positive, and confidence in [0, 1]")
    try:
        report = benchmark(args)
        path = save_report(report)
        print_table(report["results"])
        for comparison in report["agreement"]:
            print(f"Agreement {comparison['device']} {comparison['imgsz']}: "
                  f"{comparison['matched_within_tolerance']}/{comparison['reference_detections']} "
                  f"PyTorch detections matched, agrees={comparison['agrees']}")
        print(f"Results: {path}")
        if not report["results"]:
            parser.exit(1, "No benchmark cases ran. See the saved report for skipped cases.\n")
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"VISTA: {error}\n")


if __name__ == "__main__":
    main()
