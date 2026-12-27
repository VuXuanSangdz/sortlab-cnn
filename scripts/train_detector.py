"""Train a separate seven-class YOLO11 detector from a SortLab Studio backup."""
import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

NAMES = ["metal_can", "glass", "organic", "other", "paper", "plastic_bottle", "other_plastic"]
SAFE = re.compile(r"(images|labels)/(train|val)/([0-9a-f]{64})-[0-9]{1,8}\.(jpg|txt)")


def unpack(archive, root):
    root.mkdir(parents=True, exist_ok=False)
    sources = {}
    counts = {"train": [0] * 7, "val": [0] * 7}
    with zipfile.ZipFile(archive) as z:
        total = 0
        for info in z.infolist():
            match = SAFE.fullmatch(info.filename)
            if not match:
                continue
            kind, split, identity, ext = match.groups()
            if (kind, ext) not in (("images", "jpg"), ("labels", "txt")):
                raise ValueError("Unexpected file type")
            if sources.setdefault(identity, split) != split:
                raise ValueError("A source appears on both sides of the split")
            total += info.file_size
            if total > 2_000_000_000 or info.file_size > 24 * 1024 * 1024:
                raise ValueError("Unexpected archive size")
            dst = root / info.filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, dst.open("xb") as out:
                shutil.copyfileobj(src, out)
            if kind == "labels":
                for line in dst.read_text().splitlines():
                    cls, *coords = line.split()
                    if int(cls) not in range(7) or len(coords) != 4 or not all(0 <= float(n) <= 1 for n in coords):
                        raise ValueError("Invalid annotation")
                    counts[split][int(cls)] += 1
    for split in counts:
        images = {p.stem for p in (root / "images" / split).glob("*.jpg")}
        labels = {p.stem for p in (root / "labels" / split).glob("*.txt")}
        if not images or images != labels:
            raise ValueError("Missing paired images and labels. Check approved sources and split.")
    # Generate the YAML ourselves, never execute an archive's download directives.
    spec = root / "dataset.yaml"
    spec.write_text(json.dumps({"path": str(root), "train": "images/train", "val": "images/val", "names": NAMES}))
    return spec, counts


def train(args):
    from ultralytics import YOLO
    import onnx

    output = args.output.resolve()
    spec, counts = unpack(args.archive, output / "dataset")
    model = YOLO("yolo11n.pt")
    model.train(data=str(spec), imgsz=416, epochs=args.epochs, batch=args.batch, seed=42,
                project=str(output), name="fit", device=args.device, workers=2, patience=12,
                plots=False, cache=False, amp=True, save_period=5, close_mosaic=5)
    best = YOLO(str(model.trainer.best))
    if [best.names[i] for i in range(len(best.names))] != NAMES:
        raise ValueError("Unexpected class order")
    validation = best.val(data=str(spec), imgsz=416, split="val", device=args.device,
                          project=str(output), name="validation")
    exported = best.export(format="onnx", imgsz=416, dynamic=False, opset=17, simplify=False, nms=False)
    graph = onnx.load(exported)
    onnx.checker.check_model(graph)
    dims = [dim.dim_value for dim in graph.graph.output[0].type.tensor_type.shape.dim]
    if dims != [1, 11, 3549]:
        raise ValueError("Incompatible output shape")
    candidate = output / "sortlab-detector.onnx"
    # Do not distribute training paths or the training configuration.
    del graph.metadata_props[:]
    onnx.helper.set_model_props(graph, {"sortlab_classes": json.dumps(NAMES, separators=(",", ":"))})
    onnx.save_model(graph, str(candidate), save_as_external_data=False)
    import numpy as np
    import onnxruntime as ort
    session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
    probe = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, 416, 416), dtype=np.float32)})
    if len(probe) != 1 or list(probe[0].shape) != dims or not np.isfinite(probe[0]).all():
        raise ValueError("ONNX inference failed")
    report = {"classes": NAMES, "counts": counts, "shape": dims, "mAP50": float(validation.box.map50),
              "mAP50_95": float(validation.box.map), "precision": float(validation.box.mp),
              "recall": float(validation.box.mr), "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))
    return candidate, report


def stage(folder):
    report = json.loads((folder / "report.json").read_text())
    model = folder / "sortlab-detector.onnx"
    if report["classes"] != NAMES or any(not all(report["counts"][s]) for s in ("train", "val")):
        raise ValueError("Check all seven classes on independent validation sources before staging")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        raise ValueError("Detector does not match evaluation report")
    dst = Path(__file__).resolve().parents[1] / "models"
    dst.mkdir(exist_ok=True)
    shutil.copyfile(model, dst / model.name)
    (dst / "sortlab-detector.sha256").write_text(digest + "  " + model.name + "\n")
    print("Staged for local build checks only. No network deployment was performed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, default=Path("runs/sortlab"))
    parser.add_argument("--device", default="cpu", help="cpu or GPU index, e.g. 0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--stage-reviewed", type=Path)
    args = parser.parse_args()
    if args.stage_reviewed:
        stage(args.stage_reviewed)
    elif args.archive:
        train(args)
    else:
        parser.error("Supply a ZIP archive or a reviewed output folder")
