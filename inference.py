import ast
from collections.abc import Callable
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import EPFail, Fail, RuntimeException
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from detector import Detection, DetectionResult, WEIGHTS, onnx_path


CPU_EP = "CPUExecutionProvider"
CUDA_EP = "CUDAExecutionProvider"
RUNTIME_ERRORS = (RuntimeError, EPFail, Fail, RuntimeException)


class BackendUnavailable(RuntimeError):
    pass


class TorchRunner:
    def __init__(self, device: str) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailable("PyTorch CUDA is unavailable")
        if not WEIGHTS.is_file():
            raise OSError(f"Missing weights: {WEIGHTS}")
        self.device = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.model = YOLO(str(WEIGHTS)).model.float().fuse(verbose=False).eval().to(self.device)
        self.names = self.model.names
        self.label = str(self.device)

    def prepare(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)

    @torch.inference_mode()
    def forward(self, prepared: torch.Tensor) -> torch.Tensor:
        output = self.model(prepared)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return output[0] if isinstance(output, (tuple, list)) else output

    @staticmethod
    def to_host(output: torch.Tensor) -> np.ndarray:
        return output.cpu().numpy()


class OnnxRunner:
    def __init__(self, size: int, device: str, threads: int) -> None:
        self.path = onnx_path(size)
        if not self.path.is_file():
            raise OSError(f"Missing ONNX model: {self.path}. Run export_onnx.py --imgsz {size}")
        self.device = device
        self.threads = threads
        self.kernel_providers: dict[str, int] = {}
        if device == "cuda":
            if CUDA_EP not in ort.get_available_providers():
                raise BackendUnavailable("ONNX Runtime CUDA provider is unavailable")
            with TemporaryDirectory() as directory:
                probe = self._open_session(Path(directory) / "ort-profile")
                self.session = probe
                self._set_io()
                try:
                    inputs = self.prepare(np.zeros((1, 3, size, size), dtype=np.float32))
                    self.forward(inputs)
                except RUNTIME_ERRORS as error:
                    raise BackendUnavailable(f"ONNX Runtime CUDA probe failed: {error}") from error
                profile = json.loads(Path(probe.end_profiling()).read_text(encoding="utf-8"))
                self.kernel_providers = dict(Counter(
                    event["args"]["provider"] for event in profile
                    if event.get("args", {}).get("provider") and event.get("cat") == "Node"
                ))
                if CUDA_EP not in self.kernel_providers:
                    raise BackendUnavailable("ONNX Runtime profiling observed no CUDA kernels")
                del inputs, self.session, probe

        self.session = self._open_session()
        self._set_io()
        inputs = self.session.get_inputs()[0]
        if inputs.shape != [1, 3, size, size] or inputs.type != "tensor(float)":
            raise ValueError(f"Unexpected ONNX input metadata in {self.path.name}")
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.names = {int(index): name for index, name in names.items()}
        self.label = "ORT CPU"
        if device == "cuda":
            self.label = "ORT CUDA+CPU" if CPU_EP in self.kernel_providers else "ORT CUDA"

    def _open_session(self, profile_prefix: Path | None = None) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        providers = [CPU_EP]
        if self.device == "cuda":
            providers = [(CUDA_EP, {"device_id": 0, "use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC"}), CPU_EP]
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile_prefix)
        try:
            session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        except (*RUNTIME_ERRORS, ValueError) as error:
            if self.device == "cuda":
                raise BackendUnavailable(f"ONNX Runtime CUDA initialization failed: {error}") from error
            raise
        session.disable_fallback()
        expected = CUDA_EP if self.device == "cuda" else CPU_EP
        if session.get_providers()[0] != expected:
            raise BackendUnavailable(f"Requested {expected}, got {session.get_providers()}")
        return session

    def _set_io(self) -> None:
        self.input_name = self.session.get_inputs()[0].name
        (output,) = self.session.get_outputs()
        self.output_name = output.name

    def prepare(self, array: np.ndarray):
        if self.device == "cpu":
            return array
        value = ort.OrtValue.ortvalue_from_numpy(array, "cuda", 0)
        binding = self.session.io_binding()
        binding.bind_ortvalue_input(self.input_name, value)
        binding.bind_output(self.output_name, "cuda", 0)
        binding.synchronize_inputs()
        return binding, value

    def forward(self, prepared):
        if self.device == "cpu":
            return self.session.run([self.output_name], {self.input_name: prepared})[0]
        binding, _ = prepared  # Keep the input OrtValue alive during inference.
        self.session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return binding.get_outputs()[0]

    @staticmethod
    def to_host(output) -> np.ndarray:
        return output if isinstance(output, np.ndarray) else output.numpy()


def prepare_image(frame: np.ndarray, size: int) -> np.ndarray:
    padded = LetterBox(new_shape=(size, size))(image=frame)
    batch = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    batch /= 255
    return batch


def decode_predictions(
    raw: np.ndarray, shape: tuple[int, ...], size: int, names: dict[int, str], confidence: float,
) -> list[Detection]:
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 4 + len(names):
        raise ValueError(f"Unexpected YOLO11 detection output shape: {raw.shape}")
    (boxes,) = non_max_suppression(torch.from_numpy(raw), conf_thres=confidence, iou_thres=0.7, nc=len(names))
    scale_boxes((size, size), boxes[:, :4], shape[:2])
    return [
        Detection(int(label), names[int(label)], score, (x1, y1, x2, y2))
        for x1, y1, x2, y2, score, label in boxes.tolist()
    ]


class FrameDetector:
    """Common FP32 preprocessing and CPU postprocessing for both benchmark backends."""

    def __init__(self, runner: TorchRunner | OnnxRunner, size: int, confidence: float) -> None:
        self.runner = runner
        self.size = size
        self.confidence = confidence

    def prepare(self, frame: np.ndarray):
        return self.runner.prepare(prepare_image(frame, self.size))

    def detect(self, frame: np.ndarray) -> DetectionResult:
        prepared = self.prepare(frame)
        start = perf_counter_ns()
        output = self.runner.forward(prepared)
        inference_ms = (perf_counter_ns() - start) / 1e6
        detections = decode_predictions(
            self.runner.to_host(output), frame.shape, self.size, self.runner.names, self.confidence,
        )
        return DetectionResult(detections, inference_ms, self.runner.label)


def onnx_detector(
    size: int, device: str, confidence: float, *, notice: Callable[[str], None] = print,
) -> FrameDetector:
    if device == "auto":
        if torch.cuda.is_available():
            try:
                return FrameDetector(OnnxRunner(size, "cuda", threads=4), size, confidence)
            except BackendUnavailable as error:
                notice(f"ONNX CUDA unavailable ({error}). Using ONNX CPU.")
        else:
            notice("CUDA is unavailable. Using ONNX CPU.")
    chosen = "cpu" if device == "auto" else device
    return FrameDetector(OnnxRunner(size, chosen, threads=4), size, confidence)
