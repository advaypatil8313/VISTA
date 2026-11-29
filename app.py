from dataclasses import replace
from datetime import datetime
from html import escape
from importlib.metadata import version
from pathlib import Path
import platform

import streamlit as st

from dashboard_data import (
    BENCHMARKS, EVENTS, OUTPUTS, RELEASE_RESULTS, event_csv, filter_events, load_benchmark, load_events, local_files,
)
from dashboard_session import BACKENDS, VIDEO_TYPES, Metrics, MonitoringSession, Settings
from monitor_config import ANCHOR_MODES, DEFAULT_CONFIG, INDUSTRIAL_CONFIG, ZONE_METHODS, load_config, parse_config


PAGES = ("Live Monitoring", "Analytics", "Benchmarks", "Event History", "System Info")
SPATIAL_LABELS = {"bottom_center": "Bottom centre", "box_center": "Bounding box centre",
                  "box_overlap": "Bounding box overlap"}
METRICS = (
    ("Processing FPS", "fps", "{:.1f}"),
    ("Inference latency", "latency", "{:.1f} ms"),
    ("Active objects", "active", "{}"),
    ("Session-unique IDs", "unique", "{}"),
    ("IN crossings", "entries", "{}"),
    ("OUT crossings", "exits", "{}"),
    ("Active zone violations", "violations", "{}"),
    ("Session events", "events", "{}"),
)
CSS = """
<style>
[data-testid="stHeader"] {background:#151920;}
[data-testid="stMainBlockContainer"] {padding:3.65rem 1.65rem 1.5rem; max-width:1680px;}
[data-testid="stAppDeployButton"] {display:none;}
[data-testid="stSidebarContent"] {background:#111722;}
[data-testid="stSidebar"] {border-right:1px solid #2d3948;}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:1.4rem;}
[data-testid="stVerticalBlock"] {gap:.7rem;}
[data-testid="stImage"] img {border-radius:3px;display:block;object-fit:contain;
    max-height:clamp(235px,45vh,460px);background:#10151e;}
.vista-brand {padding:0 0 .9rem;border-bottom:1px solid #2d3948;margin-bottom:.55rem;}
.vista-brand strong {font-size:1.51rem;letter-spacing:.1em;}
.vista-brand span {color:#aebacc;font-size:.81rem;margin-left:.8rem;}
.vista-idle {display:grid;place-content:center;text-align:center;gap:.3rem;
    min-height:clamp(235px,40vh,420px);background:#10151e;border:1px solid #2a3545;
    border-radius:3px;color:#e2e9f4;font-size:.92rem;}
.vista-idle span {color:#a2afc0;font-size:.82rem;}
.vista-runtime {color:#aebacc;font-size:.81rem;padding-bottom:.3rem;}
.vista-metric {display:flex;align-items:center;justify-content:space-between;gap:.6rem;
    border-bottom:1px solid #2d3948;padding:.51rem 0;font-size:.83rem;}
.vista-metric span {color:#aebacc;}
.vista-metric strong {font-variant-numeric:tabular-nums;text-align:right;}
.vista-metric .violation {color:#ff8f8f;}
</style>
"""


def session() -> MonitoringSession:
    if "monitor_worker" not in st.session_state:
        st.session_state.monitor_worker = MonitoringSession()
    return st.session_state.monitor_worker


def metrics_panel(metrics: Metrics, backend: str, active: bool) -> None:
    device = f" · {metrics.device}" if metrics.device else ""
    label = "Current frame" if active else ("Last frame" if metrics.fps is not None else "Awaiting frames")
    rows = []
    for title, field, format_value in METRICS:
        value = getattr(metrics, field)
        text = format_value.format(value) if value is not None else "—"
        emphasis = ' class="violation"' if field == "violations" and value else ""
        rows.append(f'<div class="vista-metric"><span>{title}</span><strong{emphasis}>{text}</strong></div>')
    st.html(f'<div class="vista-runtime">{escape(backend + device)} · {label}</div>' + "".join(rows))
    st.caption("Unique IDs count tracks assigned by ByteTrack.")


def monitor_settings(disabled: bool, *, webcam: bool = True):
    preset = st.selectbox("Monitoring preset", ("Webcam", "Industrial", "Custom JSON"), disabled=disabled)
    alternate = None
    if preset == "Custom JSON":
        alternate = st.file_uploader("Monitoring configuration", type=["json"], disabled=disabled)
        if alternate is None:
            st.caption("Upload a monitoring configuration to use this preset.")
            return None
    try:
        config = (
            parse_config(alternate.getvalue().decode("utf-8-sig")) if alternate is not None
            else load_config(INDUSTRIAL_CONFIG if preset == "Industrial" else DEFAULT_CONFIG)
        )
    except (OSError, ValueError) as error:
        st.error(f"Monitoring configuration: {error}")
        return None

    key = alternate.file_id if alternate is not None else preset
    left, right = st.columns(2)
    zones_enabled = left.checkbox("Restricted zones", value=True, disabled=disabled, key=f"zones_{key}")
    lines_enabled = right.checkbox("Crossing lines", value=True, disabled=disabled, key=f"lines_{key}")
    zone_method = left.selectbox(
        "Zone evaluation", ZONE_METHODS, index=ZONE_METHODS.index(config.zone_method),
        format_func=SPATIAL_LABELS.get, disabled=disabled or not zones_enabled, key=f"zone_method_{key}",
    )
    line_anchor = right.selectbox(
        "Line anchor", ANCHOR_MODES, index=ANCHOR_MODES.index(config.line_anchor),
        format_func=SPATIAL_LABELS.get, disabled=disabled or not lines_enabled, key=f"line_anchor_{key}",
    )
    minimum_overlap = left.number_input(
        "Minimum box coverage", min_value=0.0, max_value=1.0, value=float(config.minimum_overlap),
        step=0.01, format="%.4f", help="Fraction of the visible box inside the zone. 0.25 means 25%.",
        disabled=disabled or not zones_enabled or zone_method != "box_overlap", key=f"minimum_overlap_{key}",
    )
    show_anchors = right.checkbox(
        "Show spatial anchors", value=config.show_anchors,
        help="Zone point is a cyan ring. Line point is an amber diamond. Overlap uses the box area.",
        disabled=disabled, key=f"show_anchors_{key}",
    )
    mirror_webcam = st.checkbox(
        "Mirror Webcam", value=config.mirror_webcam if webcam else False,
        disabled=disabled or not webcam, key=f"monitor_mirror_{key}_{webcam}",
        help="Flip the camera before processing. Recorded video keeps its original orientation.",
    )
    all_classes = st.checkbox("All Classes", value=not config.classes, disabled=disabled, key=f"all_classes_{key}")
    classes = st.text_input(
        "Monitored classes", value=", ".join(sorted(config.classes)) or "person", key=f"monitor_classes_{key}",
        help="Enter comma-separated model class names, such as person, cell phone.",
        disabled=disabled or all_classes,
    )
    selected = frozenset(name.strip().casefold() for name in classes.split(",") if name.strip())
    if not all_classes and not selected:
        st.error("Enter at least one monitored class or select All Classes.")
        return None
    regions = [
        {"Type": kind, "Name": region.name, "Enabled": enabled, "Normalized points": str(region.points)}
        for kind, entries, enabled in (
            ("Zone", config.zones, zones_enabled), ("Line", config.lines, lines_enabled),
        )
        for region in entries
    ]
    if regions:
        st.dataframe(regions, hide_index=True, width="stretch")
    return replace(
        config, classes=frozenset() if all_classes else selected,
        zones=config.zones if zones_enabled else (), lines=config.lines if lines_enabled else (),
        zone_method=zone_method, line_anchor=line_anchor, minimum_overlap=minimum_overlap,
        show_anchors=show_anchors, mirror_webcam=mirror_webcam,
    )


def save_dashboard_snapshot(jpeg: bytes) -> Path:
    directory = OUTPUTS / "snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now().strftime("dashboard_%Y%m%d_%H%M%S_%f.jpg")
    path.write_bytes(jpeg)
    return path


def live_page(worker: MonitoringSession) -> None:
    view = worker.view(renew=True)
    st.subheader("Live Monitoring")
    source_col, mode_col, backend_col, device_col, start_col, stop_col = st.columns([1.05, 1.13, 1.3, 0.85, 0.58, 0.58])
    source = source_col.selectbox("Source", ("Webcam", "Video File"), disabled=view.active)
    mode = mode_col.selectbox("Mode", tuple(BACKENDS), index=3, disabled=view.active)
    backend = backend_col.selectbox(
        "Backend", BACKENDS[mode], key=f"backend_{mode}", disabled=view.active or len(BACKENDS[mode]) == 1,
    )
    device = device_col.selectbox("Device", ("Auto", "CPU", "CUDA"), disabled=view.active or mode == "Preview")
    start_col.markdown("&nbsp;")
    stop_col.markdown("&nbsp;")
    start = start_col.button("Start", type="primary", disabled=view.active, width="stretch")
    stop = stop_col.button("Stop", disabled=view.status not in ("Starting", "Running"), width="stretch")
    video = None
    uploaded = None
    if source == "Video File":
        options = local_files(OUTPUTS, VIDEO_TYPES)
        selected = st.selectbox("Video file", [*options, "Upload a video…"],
                                format_func=lambda item: item.name if isinstance(item, Path) else item,
                                disabled=view.active)
        if isinstance(selected, Path):
            video = selected
        else:
            uploaded = st.file_uploader("Upload video", type=sorted(suffix[1:] for suffix in VIDEO_TYPES),
                                       disabled=view.active)

    with st.expander("Settings"):
        confidence_col, size_col, camera_col = st.columns(3)
        confidence = confidence_col.slider("Confidence", 0.01, 1.0, 0.10 if mode in ("Tracking", "Monitor") else 0.25,
                                           step=0.01, key=f"confidence_{mode}", disabled=view.active or mode == "Preview")
        size = size_col.selectbox("Input resolution", (320, 640), index=1, disabled=view.active or mode == "Preview")
        camera = camera_col.number_input("Webcam index", min_value=0, step=1,
                                         disabled=view.active or source != "Webcam")
        webcam = source == "Webcam"
        config = monitor_settings(view.active, webcam=webcam) if mode == "Monitor" else None
        if mode == "Monitor":
            mirror_webcam = config.mirror_webcam if config is not None else False
        else:
            mirror_webcam = st.checkbox(
                "Mirror Webcam", value=webcam, disabled=view.active or not webcam,
                key=f"preview_mirror_{webcam}", help="Recorded video keeps its original orientation.",
            )
        snapshot_col, reset_col = st.columns(2)
        if snapshot_col.button("Save snapshot", disabled=view.jpeg is None and not view.active):
            snapshot = worker.view().jpeg
            if snapshot is not None:
                try:
                    st.success(f"Saved {save_dashboard_snapshot(snapshot).name} in outputs/snapshots.")
                except OSError as error:
                    st.error(str(error))
            else:
                st.info("Wait for the first video frame.")
        if reset_col.button("Reset session", disabled=view.active or view.status == "Idle"):
            st.session_state.monitor_worker = MonitoringSession()
            st.rerun()

    if stop:
        worker.stop()
        st.rerun()
    if start:
        try:
            upload = None
            if source == "Video File" and video is None:
                if uploaded is None:
                    raise ValueError("Select an existing video or upload one.")
                upload = Path(uploaded.name).suffix.lower(), uploaded.getbuffer()
            settings = Settings(
                mode, backend, device.lower(), confidence, size, int(camera), video, config,
                mirror_webcam=webcam and mirror_webcam,
            )
            worker.start(settings, upload)
            st.rerun()
        except (OSError, RuntimeError, ValueError) as error:
            st.error(str(error))

    @st.fragment(run_every=0.2 if view.active else None)
    def live_content():
        current = worker.view(renew=True)
        if view.active and not current.active:
            st.rerun()
        preview_col, metrics_col = st.columns([3.05, 1], gap="medium")
        with preview_col, st.container(border=True, key="preview_panel"):
            st.markdown("**Video preview**")
            if current.jpeg is not None:
                st.image(current.jpeg, width="stretch")
            else:
                detail = "Opening source and preparing the selected backend." if current.active else "Select a source and press Start."
                st.html(f'<div class="vista-idle">No video frames<span>{detail}</span></div>')
            if current.metrics.violations and current.active:
                st.error(f"Restricted zone · {current.metrics.violations} active violation(s)")
            if current.status == "Error":
                st.error(current.detail)
            else:
                st.caption(" · ".join(part for part in (current.status, current.detail) if part))
        with metrics_col, st.container(border=True, key="session_metrics"):
            st.markdown("**Session metrics**")
            metrics_panel(current.metrics, current.selection.backend if current.selection else backend, current.active)

    @st.fragment(run_every=1.0 if view.active else None)
    def recent_events():
        current = worker.view()
        st.markdown("**Recent events**")
        if current.recent:
            rows = [
                {"Time (UTC)": event.timestamp[11:23], "Track ID": event.track_id, "Class": event.object_class,
                 "Event": event.event_type, "Zone / line": event.region}
                for event in reversed(current.recent)
            ]
            st.dataframe(rows, hide_index=True, width="stretch", height="auto")
        else:
            st.caption("Events appear here when the monitor detects a zone transition or line crossing.")

    live_content()
    recent_events()


def analytics_page(worker: MonitoringSession) -> None:
    st.subheader("Analytics")
    active = worker.view().active

    @st.fragment(run_every=2.0 if active else None)
    def show_analytics():
        view = worker.view(renew=True, full=True)
        if active and not view.active:
            st.rerun()
        if not view.history:
            st.info("Start a session in Live Monitoring to collect analytics.")
            return
        st.caption(f"{view.status} session · {len(view.history)} recent metric samples")
        for column, (title, name) in zip(st.columns(3), (
            ("Processing FPS", "fps"), ("Inference latency (ms)", "latency"), ("Active objects", "active"),
        ), strict=True):
            values = [{"Elapsed (s)": item.elapsed, title: getattr(item, name)}
                      for item in view.history if getattr(item, name) is not None]
            with column:
                st.markdown(f"**{title}**")
                if values:
                    st.line_chart(values, x="Elapsed (s)", y=title, height=170, color="#6694d9")
                else:
                    st.caption("Unavailable in this mode.")
        if view.metrics.entries is not None:
            st.markdown(f"**Line crossings** · IN {view.metrics.entries} · OUT {view.metrics.exits}")
        if view.event_counts:
            st.markdown("**Events by type**")
            counts = [{"Event": kind, "Count": count} for kind, count in sorted(view.event_counts.items())]
            st.bar_chart(counts, x="Event", y="Count", horizontal=True, height=170, color="#6694d9")
        else:
            st.caption("No spatial events in this session.")

    show_analytics()


def benchmarks_page() -> None:
    st.subheader("Benchmarks")
    files = [*local_files(BENCHMARKS, {".json"}), *local_files(RELEASE_RESULTS, {".json"})]
    if not files:
        st.info("No saved benchmark reports found.")
        return
    file_col, size_col, boundary_col = st.columns([2.4, 0.8, 1])
    path = file_col.selectbox("Benchmark report", files, format_func=lambda item: item.name)
    try:
        report = load_benchmark(path)
    except ValueError as error:
        st.error(str(error))
        return
    size = size_col.selectbox("Input resolution", (320, 640))
    boundary = boundary_col.selectbox("Latency boundary", ("Model only", "Detection pipeline"))
    key = "model_only" if boundary == "Model only" else "pipeline"
    rows = []
    for row in report["results"]:
        if row["imgsz"] != size:
            continue
        stats = row["timings"][key]
        memory = row.get("memory_bytes", {}).get("after", {})
        rows.append({
            "Backend / device": f"{'PyTorch' if row['backend'] == 'torch' else 'ONNX'} · {row['execution']}",
            "Precision": row.get("precision"), "Warm-up": row.get("warmup"), "Iterations": row.get("iterations"),
            "Mean (ms)": round(stats["mean_ms"], 2), "Median (ms)": round(stats["median_ms"], 2),
            "P95 (ms)": round(stats["p95_ms"], 2), "FPS": round(stats["fps"], 1),
            "Speedup vs backend CPU": rounded(stats.get("speedup_vs_same_backend_cpu")),
            "Process RSS (MiB)": rounded(memory.get("process_rss_bytes"), 2 ** 20),
            "Available RAM (GiB)": rounded(memory.get("system_ram_available_bytes"), 2 ** 30),
            "Device free VRAM (MiB)": rounded(memory.get("gpu_device_free_bytes"), 2 ** 20),
        })
    environment = report.get("environment", {})
    hardware = " · ".join(str(environment[name]) for name in ("cpu", "nvidia_smi_name_driver_memory") if environment.get(name))
    if hardware:
        st.caption(hardware)
    st.caption("Saved detection measurements. Full monitoring adds tracking, spatial rules and preview rendering.")
    if rows:
        st.bar_chart(rows, x="Backend / device", y="Mean (ms)", horizontal=True, height=205, color="#6694d9")
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("This report contains no measurements for the selected input size.")
    with st.expander("Experiment settings"):
        st.json({"input": report.get("input", {}), "settings": report.get("settings", {}),
                 "environment": environment, "skipped": report.get("skipped", [])}, expanded=1)
    try:
        st.download_button("Download benchmark JSON", path.read_bytes(), file_name=path.name, mime="application/json")
    except OSError:
        st.warning("The report file is no longer available for download.")


def rounded(value, divisor=1):
    return round(value / divisor, 2) if type(value) in (int, float) else None


def events_page() -> None:
    st.subheader("Event History")
    files = local_files(EVENTS, {".csv"})
    if not files:
        st.info("No monitoring session logs found in outputs/events.")
        return
    path = st.selectbox("Session log", files, format_func=lambda item: item.name)
    try:
        rows, skipped = load_events(path)
    except ValueError as error:
        st.error(str(error))
        return
    if skipped:
        st.warning(f"Skipped {skipped} malformed event row(s).")
    if not rows:
        st.info("This session contains no recorded events.")
        return
    event_col, class_col, track_col = st.columns(3)
    kinds = event_col.multiselect("Event type", sorted({row["event_type"] for row in rows}))
    classes = class_col.multiselect("Object class", sorted({row["object_class"] for row in rows}))
    track = track_col.selectbox("Track ID", [None, *sorted({row["track_id"] for row in rows})],
                               format_func=lambda item: "All IDs" if item is None else str(item))
    selected = filter_events(rows, kinds, classes, track)
    st.caption(f"{len(selected)} of {len(rows)} events · Timestamps in UTC")
    if selected:
        st.dataframe(list(reversed(selected)), hide_index=True, width="stretch",
                     column_config={"timestamp": "Timestamp (UTC)", "track_id": "Track ID", "region": "Zone / line"})
        st.download_button("Download filtered CSV", event_csv(selected), file_name=path.name, mime="text/csv")
    else:
        st.info("No events match these filters.")


@st.cache_data(ttl=30, show_spinner=False)
def capabilities():
    import onnxruntime as ort
    import torch

    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_properties(0) if cuda else None
    return {
        "Operating system": platform.platform(), "Python": platform.python_version(),
        "OpenCV": version("opencv-python"), "NumPy": version("numpy"), "PyTorch": version("torch"),
        "Ultralytics": version("ultralytics"), "ONNX Runtime": ort.__version__, "Streamlit": st.__version__,
        "PyTorch CUDA available": "Yes" if cuda else "No", "PyTorch CUDA build": torch.version.cuda or "—",
        "GPU": gpu.name if gpu else "—", "GPU memory": f"{gpu.total_memory / 2 ** 30:.1f} GiB" if gpu else "—",
        "Advertised ONNX providers": ", ".join(ort.get_available_providers()), "Model": "YOLO11n",
    }


def system_page(worker: MonitoringSession) -> None:
    st.subheader("System Info")
    view = worker.view(renew=True)
    if view.active and view.selection:
        st.caption(f"Current session · {view.selection.mode} · {view.selection.backend} · {view.metrics.device or 'Awaiting frames'}")
    else:
        st.caption("No active inference session.")
    system_col, backend_col = st.columns([1.65, 1])
    with system_col:
        st.markdown("**Environment**")
        try:
            fields = [{"Property": name, "Value": value} for name, value in capabilities().items()]
            st.dataframe(fields, hide_index=True, width="stretch", height=36 * (len(fields) + 1))
        except (OSError, ImportError, RuntimeError) as error:
            st.error(f"System information unavailable: {error}")
    with backend_col:
        st.markdown("**Supported modes**")
        st.dataframe([{"Mode": mode, "Backend": ", ".join(options)} for mode, options in BACKENDS.items()],
                     hide_index=True, width="stretch", height="auto")
        st.caption("Actual execution device is shown once frames are processed.")


def main() -> None:
    st.set_page_config(page_title="VISTA", layout="wide", initial_sidebar_state="auto")
    st.html(CSS)
    with st.sidebar:
        st.markdown("**VISTA**")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.html('<div class="vista-brand"><strong>VISTA</strong><span>Intelligent Visual Perception System</span></div>')
    worker = session()
    if page != "Live Monitoring" and page != "Analytics":
        active = worker.view().active

        @st.fragment(run_every=2.0 if active else None)
        def keep_session():
            if active and not worker.view(renew=True).active:
                st.rerun()

        keep_session()
    if page == "Live Monitoring":
        live_page(worker)
    elif page == "Analytics":
        analytics_page(worker)
    elif page == "Benchmarks":
        benchmarks_page()
    elif page == "Event History":
        events_page()
    else:
        system_page(worker)


if __name__ == "__main__":
    main()
