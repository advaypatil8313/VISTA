# VISTA technical architecture

## Frames and model execution

1. `capture.py` opens a local source, requests 640×480 for webcams, and yields OpenCV BGR arrays in their processing orientation. Webcam mirroring uses a horizontal flip before any downstream work. Video files keep their stored orientation. The capture context releases the source on exit.
2. `detector.py` calls the pretrained YOLO11n model once per frame. For tracking and monitoring it uses Ultralytics’ persistent ByteTrack integration. Each source gets a fresh tracker. `tracker.py` keeps recent box-centre trajectories and a set of all assigned IDs for the session.
3. `spatial.py` evaluates detections with an assigned ID and an eligible class. It updates zone membership, directional crossings, and the optional anchor overlay. `event_log.py` appends transitions to a new CSV for each monitoring session with UTC timestamps, source-frame numbers, IDs, classes, regions, and confidence.
4. `display.py` draws the preview on a copy, using the same geometry in OpenCV and Streamlit. The engine uses normalized source coordinates and the renderer scales them to the preview. Snapshots use the rendered orientation.

PyTorch runs detection, tracking, and monitoring on CPU or CUDA. `export_onnx.py` validates static batch-one FP32 exports at 320 and 640 with opset 17. The ONNX models emit raw predictions. `inference.py` shares letterboxing, RGB conversion, normalization, CPU NMS and projection back to source coordinates between the benchmark backends. ONNX is a detection backend. CUDA selection checks the actual provider through a profiling run. The verified CUDA setup uses the runtime libraries packaged with PyTorch. [Ultralytics export](https://docs.ultralytics.com/modes/export/) · [ONNX Runtime CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Spatial rules

- **Zone point modes.** Evaluate the original box bottom centre or the centre of the box clipped to the frame. Use signed distance from `cv2.pointPolygonTest`. A neutral band around the polygon preserves the previous decision. A first sighting clearly inside generates a zone entry.
- **Zone overlap mode.** Clip the configured polygon against the four edges of the visible box. Compute intersection area by a signed shoelace sum. For a concave polygon, overlapping connector edges along the clipping boundaries cancel in the sum. Divide the intersection area by visible box area. Entry requires positive area and the configured minimum coverage. Exit uses that threshold minus the tolerance, and zero area is always outside. Self-intersecting polygons are rejected at config validation. [Sutherland–Hodgman polygon clipping](https://doi.org/10.1145/360767.360802)
- **Directional crossings.** A directed line maps each anchor to a signed distance and a fractional position along the segment. An observed path must meet the finite segment and then reach the opposite side beyond the tolerance band. A cross from the negative to positive side is IN. Returning across the line under the same rules can generate OUT.
- **State and deduplication.** Each ID stores zone membership and the recent line observations. Membership changes produce one event each. A short tracking gap preserves zone membership and clears the unfinished line path. Only visible tracks contribute to active violations. Stale state expires, disappearance alone produces no exit, and a newly assigned ID starts with fresh state.

The mirror operation changes the frame handed to both models and spatial rules. Coordinates, paths and line direction therefore share the displayed orientation. Monitoring configuration is fixed for the active session. Stop and start to apply any settings change.

## Dashboard and resources

`app.py` owns widget state and rendering. `dashboard_session.py` runs capture and inference on a worker thread, without calling Streamlit from the worker. One capture per server process prevents competing dashboard sessions. The worker publishes the latest JPEG, keeps a bounded recent-event list, and samples up to 600 historical metric points. Streamlit refreshes the preview and event table on separate timers.

Stop and EOF unwind the capture, CSV, and temporary upload contexts. A heartbeat renews a 20-second browser lease, checked between frame operations. A blocked camera driver can delay release. Detection-only models can be reused in a browser session when backend, device, resolution, and confidence settings match. Tracking and spatial state start fresh for every source. `dashboard_data.py` reads existing event logs and benchmark reports for display and download.

## Benchmarks

`benchmark.py` compares FP32, batch-one inference with the same decoded frames, confidence threshold, preprocessing, and CPU postprocessing. Model-only samples time synchronized forward execution with resident input and output. Pipeline samples include BGR-to-model preparation, transfers, forward execution, CPU NMS and box decoding. Both exclude loading, warm-up, decode, dashboard refresh, and monitoring logic.

Reports capture mean, median, P95, min and max latency and throughput. Speedup uses each backend’s CPU result at the same resolution and timing boundary. Memory measurements are snapshots of system availability, process RSS and device-wide free VRAM. The saved Phase 5 report also compares class, count, box IoU and confidence agreement on the sampled frames.

## Third-party licensing

The Ultralytics package and pretrained YOLO11n weights are covered by Ultralytics’ AGPL-3.0 terms or a separately obtained Enterprise license. The original ByteTrack project is MIT-licensed, while this application runs the tracker distributed in the Ultralytics package. Review the specific license and any corresponding-source requirements before publishing or deploying. Keeping model files in an ignored directory is a repository hygiene measure. [Ultralytics licensing](https://www.ultralytics.com/license) · [ByteTrack license](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE)

The pinned package metadata identifies PyTorch and torchvision as BSD-family, NumPy as predominantly BSD with bundled component notices, OpenCV Python, ONNX and Streamlit as Apache-2.0, ONNX Runtime as MIT, and lap and psutil as BSD. Consult installed license and notice files for redistribution, including third-party components and CUDA vendor runtime terms. VISTA has no project license assigned.

## Post-MVP backlog

- Review misclassifications and tune detection confidence against natural footage.
- Compare YOLO11n, YOLO11s and YOLO11m for detection quality, latency, and memory.
- Evaluate box smoothing, tracking ID consistency, and ByteTrack tuning.
- Measure live-camera latency and preview movement smoothness.
- Evaluate FP16 and TensorRT as separate benchmark configurations.
