"""Run the exported files in skellytracker, and compare the detections with those of LibreYOLO (see `upstream`):

    uv run python -m libreyolo_exporter.parity.host --family libreyolo26_pose --root exports \\
        --pictures <folder> --upstream temp/parity --sizes n --provider cpu --batch 3

`--provider` is a key of an execution provider of skellytracker, for example `cpu`, `cuda` or `trt-rtx`. For a batch other
than 3, skellytracker makes the file with its batch conversion.

`pixels` and `score` are the largest differences of a detection to its nearest row before the NMS: the precision of the file.
`pixels_after_nms` compares the final detections. It is larger when two cells of one object have almost the same score, because
the NMS can then keep the other cell. `missing` and `extra` count final detections with no partner.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from libreyolo_exporter.export.compare import difference, positions
from libreyolo_exporter.families import BATCH, BATCHES, FIELDS, POINT_FIELDS, PRECISIONS, SIZES, load_family, onnx_name, sidecar_path

SAME_PIXELS = 8.0  # Two detections of one class with a larger distance, in pixels of the input, are different objects.


def open_detector(sidecar, root: Path, family, size: str, precision: str, provider: str, batch: int, threads: int | None = None):
    """The detector of skellytracker for a file under the export root, and the report of its session."""
    from skellytracker.core.detectors.generic.batch_conversion import model_batch_convert
    from skellytracker.core.detectors.generic.object_detector import GenericObjectDetector
    from skellytracker.core.eps.session import build_session

    path = root / family.SIDECAR_FOLDER / onnx_name(family, size, precision)
    model = path if batch == BATCH else model_batch_convert(path, source_batch=BATCH, target_batch=batch)
    session, report = build_session(model, execution_provider=provider, cpu_threads=threads)
    return GenericObjectDetector(sidecar, size, precision, session), report


def rows_of(found) -> np.ndarray:
    """The detections of skellytracker for one picture, in the columns of the ONNX file."""
    columns = [found.boxes, np.asarray(found.scores)[:, None], np.asarray(found.class_indices)[:, None]]
    if found.keypoints is not None:
        points = np.concatenate([found.keypoints.keypoints, found.keypoints.raw_scores[..., None]], axis=-1)
        columns.append(points.reshape(len(points), points.shape[1] * len(POINT_FIELDS)))
    return np.column_stack(columns).astype(np.float64)


def match(theirs: np.ndarray, ours: np.ndarray, scale: float) -> dict[str, float]:
    """Pair the detections of one picture, the best first. `missing` and `extra` count those with no partner."""
    free = list(range(len(ours)))
    result = {"pixels": 0.0, "score": 0.0, "missing": 0, "extra": 0}
    scores = [4, *range(len(FIELDS) + 2, theirs.shape[-1], len(POINT_FIELDS))]
    for row in theirs[np.argsort(-theirs[:, 4])]:
        near = {i: np.abs(positions(ours[i : i + 1]) - positions(row[None])).max() * scale for i in free if ours[i, 5] == row[5]}
        best = min(near, key=near.get, default=None)
        if best is None or not near[best] <= SAME_PIXELS:
            result["missing"] += 1
            continue
        free.remove(best)
        result["pixels"] = max(result["pixels"], float(near[best]))
        result["score"] = max(result["score"], float(np.abs(ours[best, scores] - row[scores]).max()))
    result["extra"] = len(free)
    return result


def without_nms(detector):
    """A detector with the same session that gives each row, in pixels of the picture."""
    decode = detector.sidecar.object.decode.model_copy(update={"selection": "none", "nms": None})
    return type(detector)(detector.sidecar, detector.size, detector.precision, detector.session, decode)


def compare_size(detector, upstream: Path, folder: Path, batch: int) -> dict:
    """The worst difference over all pictures. The pictures run in groups of `batch`, as in FreeMoCap.

    `pixels` and `score` compare with the nearest row before the NMS. Two rows of one object can lie almost on each other with
    other scores, so for the score, `score_after_nms` is the value to read.
    """
    import cv2

    data = np.load(upstream)
    names = [key.removeprefix("rows/") for key in data.files if key.startswith("rows/")]
    total = {"pictures": len(names), "detections": 0, "pixels": 0.0, "score": 0.0, "pixels_after_nms": 0.0, "score_after_nms": 0.0, "missing": 0, "extra": 0}
    rows, limit = without_nms(detector), float(data["score"])
    for start in range(0, len(names), batch):
        group = names[start : start + batch]
        images = [cv2.imread(str(folder / name), cv2.IMREAD_COLOR) for name in group]
        results = (detector.detect(images, min_score=limit), rows.detect(images, min_score=limit / 2))
        for name, image, found, each in zip(group, images, *results, strict=True):
            theirs, scale = data[f"rows/{name}"], float(data["side"]) / max(image.shape[:2])
            final = match(theirs, rows_of(found), scale)
            cells = difference(theirs, rows_of(each), scale)
            total["detections"] += len(theirs)
            total["missing"] += final["missing"]
            total["extra"] += final["extra"]
            for key in ("pixels", "score"):
                total[f"{key}_after_nms"] = max(total[f"{key}_after_nms"], final[key])
            for key in ("pixels", "score"):
                total[key] = float(np.maximum(total[key], cells[key]))
    return total


def main() -> None:
    from skellytracker.core.model_spec.loader import load_sidecar

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pictures", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument("--precisions", nargs="+", default=PRECISIONS, choices=PRECISIONS)
    parser.add_argument("--provider", default="cpu")
    parser.add_argument("--batch", type=int, default=BATCH, choices=BATCHES)
    args = parser.parse_args()
    sidecar = load_sidecar(sidecar_path(args.family, args.root), args.root)
    for size in args.sizes:
        for precision in args.precisions:
            detector, report = open_detector(sidecar, args.root, args.family, size, precision, args.provider, args.batch)
            result = compare_size(detector, args.upstream / f"{args.family.MODEL_ID}-{size}.npz", args.pictures, args.batch)
            print(json.dumps({"size": size, "precision": precision, "provider": args.provider, "batch": args.batch, **result}), flush=True)
            print("  session:", report, flush=True)


if __name__ == "__main__":
    main()
