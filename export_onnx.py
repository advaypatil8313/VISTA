import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import onnx
from ultralytics import YOLO

from detector import WEIGHTS, onnx_path


def export_model(size: int) -> Path:
    if not WEIGHTS.is_file():
        raise OSError(f"Missing weights: {WEIGHTS}")
    target = onnx_path(size)
    with TemporaryDirectory(dir=target.parent) as directory:
        source = Path(directory) / WEIGHTS.name
        shutil.copyfile(WEIGHTS, source)
        exported = Path(YOLO(str(source)).export(
            format="onnx", imgsz=size, batch=1, dynamic=False, half=False,
            opset=17, simplify=False, nms=False, device="cpu",
        ))
        model = onnx.load(exported)
        onnx.checker.check_model(model, full_check=True)
        input_type = model.graph.input[0].type.tensor_type
        dimensions = [dimension.dim_value for dimension in input_type.shape.dim]
        if dimensions != [1, 3, size, size] or input_type.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"Unexpected ONNX input: {dimensions}, type {input_type.elem_type}")
        exported.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and validate static FP32 YOLO11n ONNX models.")
    parser.add_argument("--imgsz", type=int, choices=(320, 640), nargs="+", default=[320, 640])
    args = parser.parse_args()
    try:
        for size in args.imgsz:
            print(f"Validated {export_model(size)}")
    except (OSError, RuntimeError, ValueError, onnx.checker.ValidationError) as error:
        parser.exit(1, f"VISTA: {error}\n")


if __name__ == "__main__":
    main()
