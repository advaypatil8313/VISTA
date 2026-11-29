# VISTA — Intelligent Visual Perception System

VISTA is a real-time, GPU-accelerated computer vision system designed for object detection, multi-object tracking, spatial reasoning, and intelligent visual monitoring.

The system combines pretrained deep learning models with custom spatial algorithms to detect restricted-zone violations, analyse object movements, perform directional counting, and generate automated event logs.

VISTA supports PyTorch and ONNX Runtime inference with NVIDIA CUDA acceleration, alongside an integrated dashboard for live monitoring, performance analytics, event history, and inference benchmarking.

**Technology Stack:** Python, OpenCV, NumPy, YOLO11n, ByteTrack, PyTorch, CUDA, ONNX Runtime, and Streamlit.

---

## Architecture

```mermaid
flowchart LR
    A[Webcam or recorded video] --> B[OpenCV capture]
    B --> C[Optional webcam mirror]
    C --> D[YOLO11n on PyTorch or ONNX Runtime]
    D --> E[ByteTrack in PyTorch tracking modes]
    E --> F[VISTA spatial rules]
    F --> G[Session CSV]
    C --> H[OpenCV preview or Streamlit dashboard]
    D --> H
    E --> H
    F --> H
    I[Saved benchmark JSON] --> H
```

| Location | Responsibility |
| --- | --- |
| `main.py`, `capture.py`, `display.py` | CLI, frame capture, overlays, snapshots |
| `detector.py`, `inference.py`, `tracker.py` | Detection backends and trajectory history |
| `spatial.py`, `monitor_config.py`, `monitor*.json`, `event_log.py` | Geometry, monitoring presets, event transitions and CSV |
| `app.py`, `dashboard_session.py`, `dashboard_data.py` | Dashboard pages, background worker and report readers |
| `export_onnx.py`, `benchmark.py`, `results/` | Model export, benchmark tools and sanitized measured results |
| `tests/`, [ARCHITECTURE.md](ARCHITECTURE.md) | Regression coverage and technical notes |

## Setup on Windows

Run from the repository directory with 64-bit Python 3.11. Create an environment and choose **one** PyTorch install command.

```powershell
py -3.11 -m venv .venv

# CPU
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu

# OR NVIDIA CUDA 12.6
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
```

Install the pinned dependencies and place the official pretrained weights in the ignored model directory.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
New-Item -ItemType Directory -Path .\models\weights -Force | Out-Null
Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt' -OutFile .\models\weights\yolo11n.pt
```

On the verified Windows setup, ONNX Runtime CUDA reused the CUDA 12.x and cuDNN 9 libraries bundled with PyTorch. The pinned `onnxruntime-gpu` wheel provides both execution providers. Use that single distribution in this environment. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) · [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [Ultralytics weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

## Run VISTA

Run these commands from the repository root. Replace `.\outputs\sample.mp4` with the path to a local video.

```powershell
# Dashboard
.\.venv\Scripts\python.exe -m streamlit run app.py

# Basic webcam preview
.\.venv\Scripts\python.exe .\main.py

# Detection or tracking on an existing local video
.\.venv\Scripts\python.exe .\main.py --video .\outputs\sample.mp4 --detect --device auto
.\.venv\Scripts\python.exe .\main.py --video .\outputs\sample.mp4 --track --device auto

# Webcam monitoring with either preset
.\.venv\Scripts\python.exe .\main.py --monitor --config .\monitor.json
.\.venv\Scripts\python.exe .\main.py --monitor --config .\monitor.industrial.json
```

Open the dashboard, choose **Live Monitoring**, then select a source and mode and press **Start**. The other pages cover analytics, benchmarks, event history, and system information. In OpenCV, **Q** quits, **G** toggles grayscale, and **S** saves a snapshot. [Open the local dashboard](http://127.0.0.1:8501)

### Monitoring presets and mirroring

| Preset | Classes | Zone and line anchor | Webcam mirror |
| --- | --- | --- | --- |
| Webcam | All tracked classes | Visible box centre | On |
| Industrial | Person | Bottom centre | Off |

Dashboard **Settings** lets you select classes, use a custom JSON file, switch zone evaluation to **Bounding box overlap**, and show the spatial anchors. JSON coordinates are normalized from the top left. In overlap mode, `minimum_overlap` is the fraction of the visible box inside the actual polygon. Directional lines require a tracked anchor to cross the finite segment. Events are written to `outputs/events/` and snapshots to `outputs/snapshots/`.

The dashboard’s **Mirror Webcam** toggle and CLI flags `--mirror-webcam` and `--no-mirror-webcam` control capture orientation before inference. Stop and restart the dashboard session to change it. Recorded video retains its source orientation.

### ONNX and benchmarks

Export the existing weights, then use either `320` or `640` for ONNX detection. The benchmark examples use a public sample image. You can supply your own image or video instead.

```powershell
.\.venv\Scripts\python.exe .\export_onnx.py --imgsz 320 640
.\.venv\Scripts\python.exe .\main.py --detect --backend onnx --device auto --imgsz 320
New-Item -ItemType Directory -Path .\outputs -Force | Out-Null
Invoke-WebRequest -Uri 'https://ultralytics.com/images/bus.jpg' -OutFile .\outputs\bus.jpg
.\.venv\Scripts\python.exe .\benchmark.py --image .\outputs\bus.jpg --backend all --device all --imgsz 320 640 --warmup 10 --iterations 50 --threads 4
```

### Measured results

FP32, batch 1, eight decoded frames from a generated motion clip, 10 warm-ups, and 50 samples per timing boundary. Hardware was an AMD Ryzen 7 155 and NVIDIA RTX 3050 Laptop GPU. Values are mean milliseconds per frame. [Sanitized report](results/yolo11n-fp32-laptop.json)

| Backend | 320 model | 320 pipeline | 640 model | 640 pipeline | Pipeline speedup vs same-backend CPU, 320 / 640 |
| --- | ---: | ---: | ---: | ---: | --- |
| PyTorch CPU | 25.84 | 27.70 | 58.15 | 61.80 | Baseline |
| PyTorch CUDA | 10.04 | 13.22 | 10.08 | 16.24 | 2.10× / 3.81× |
| ONNX Runtime CPU | 12.12 | 14.68 | 48.40 | 53.60 | Baseline |
| ONNX Runtime CUDA | 7.09 | 10.31 | 8.60 | 15.21 | 1.42× / 3.52× |

Model timing covers synchronized forward inference with resident tensors. Detection pipeline timing starts with a decoded frame and includes preprocessing, transfers, and postprocessing. Full monitoring also does tracking, spatial rules, CSV handling, and rendering. The dashboard reports measured processing FPS for the active session, separate from the benchmark table.

## Tests and limitations

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Detection depends on visible image content and model confidence. ByteTrack can assign a new ID after tracking loss. ONNX supports detection. The dashboard uses one capture per server process. The recorded benchmark tests compare backend predictions on the same input, while evaluation on natural footage remains open. See the [future improvements](ARCHITECTURE.md#post-mvp-backlog).

## Licensing

VISTA is licensed under [GNU AGPL-3.0](LICENSE). Ultralytics publishes its package and YOLO11 weights under AGPL-3.0 and offers a separate Enterprise license. Review its terms for the intended distribution or deployment. ByteTrack’s upstream implementation is MIT-licensed. See [dependency notes](ARCHITECTURE.md#third-party-licensing). [Ultralytics licensing](https://www.ultralytics.com/license) · [ByteTrack license](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE)
