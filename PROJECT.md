# VISTA

VISTA (Intelligent Visual Perception System) is a software-only computer vision MVP for technical learning and a placement portfolio. It should run on a laptop using CPU inference, with optional GPU acceleration.

## Architecture

OpenCV reads images, video files, or a webcam and supplies NumPy frames. A lightweight YOLO detector produces bounding boxes, classes, and confidence scores. The initial backend uses PyTorch, with ONNX Runtime added behind the same detector interface. ByteTrack associates detections across video frames and assigns track IDs. The spatial rules layer uses tracked positions for trajectories, counting, and restricted-zone entry events. A shared pipeline exposes annotated frames, alerts, and event logs to a lightweight Streamlit dashboard. A benchmark runner measures inference using consistent inputs and settings across available backends and devices.

## Roadmap

| Phase | Deliverable |
| --- | --- |
| 0 | Inspect the environment, initialize Git, and document the project. |
| 1 | Set up a project virtual environment and verify OpenCV image and video input and output. |
| 2 | Run lightweight YOLO detection on images and real-time video. |
| 3 | Add ByteTrack, track IDs, object counts, and movement trajectories. |
| 4 | Add restricted-zone rules, automated alerts, and event logging. |
| 5 | Export to ONNX, run ONNX Runtime inference, and benchmark CPU and available GPU backends. |
| 6 | Integrate the processing pipeline and results into Streamlit. |
| 7 | Test the MVP, document usage and results, and prepare the repository for GitHub. |
