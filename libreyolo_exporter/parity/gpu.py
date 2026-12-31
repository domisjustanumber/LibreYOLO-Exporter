"""Check each file on each GPU EP that decides, with the pictures of the parity run. It uses the GPU, and runs after `upstream`:

    uv run python -m libreyolo_exporter.parity.gpu --family libreyolo26_pose --root exports --upstream temp/parity

The rules are "Opset and GPU placement" of `validation-and-publishing.md` of skellyspecs. An fp16 file is compared with the
fp32 file on the same EP, and an fp32 file with itself on the CPU EP. The comparison uses the detections after the NMS, in
pixels of the model input. A node on the CPU EP is a fault, but on `directml` the count is only a record. The largest number
of the network must have room in fp16. The exit code is 1 when a file fails.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from libreyolo_exporter.export.compare import overlap, select
from libreyolo_exporter.export.graph import HALF_LIMIT, largest_value
from libreyolo_exporter.families import BATCH, FIELDS, INPUT, MIN_SCORE, POINT_FIELDS, SIZES, load_family, onnx_name

EPS = {"fp16": ("cuda", "trt-rtx"), "fp32": ("cuda", "trt-rtx", "directml")}
SCORE_MEAN, SHARE = 0.05, 0.1
MIN_IOU, MOVE, DIAGONAL = 0.9, 1.0, 0.01  # a box; px, for a box and a keypoint; a part of the diagonal of the reference box


def run(path: Path, provider: str, images: np.ndarray) -> tuple[np.ndarray, dict]:
    """The rows of each picture, and the facts of the session. Each slot of a batch has another picture."""
    from skellytracker.core.eps.session import build_session

    session, report = build_session(path, execution_provider=provider)
    order = np.arange(-(-len(images) // BATCH) * BATCH) % len(images)
    rows = np.concatenate([session.run(None, {INPUT: images[group]})[0] for group in order.reshape(-1, BATCH)])
    return rows[: len(images)], {"nodes": dict(report.nodes_by_ep), "cpu_nodes": report.cpu_nodes, "cpu_types": list(report.cpu_op_types)}


def pairs(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int, float]]:
    """One-to-one pairs of the same class, the largest IoU first."""
    near = sorted(((overlap(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[5] == y[5]), reverse=True)
    result, left, right = [], set(), set()
    for share, i, j in near:
        if share > 0 and i not in left and j not in right:
            result.append((i, j, share))
            left.add(i), right.add(j)
    return result


def judge(reference: np.ndarray, other: np.ndarray, cpu: np.ndarray) -> dict:
    """Compare the rows of `other` with those of `reference`. An input is lost when only `cpu` has finite values for it."""
    boxes, points, scores, point_scores, alone = [], [], [], [], 0
    for a, b in zip(reference.astype(np.float64), other.astype(np.float64), strict=True):
        a, b = select(a, MIN_SCORE), select(b, MIN_SCORE)
        found = pairs(a, b)
        alone += len(a) + len(b) - 2 * len(found)
        for i, j, share in found:
            scores.append(abs(a[i, 4] - b[j, 4]))
            boxes.append(share < MIN_IOU and np.abs(a[i, :4] - b[j, :4]).max() > MOVE)
            first, second = (rows[len(FIELDS) :].reshape(-1, len(POINT_FIELDS)) for rows in (a[i], b[j]))
            point_scores += list(np.abs(first[:, 2] - second[:, 2]))
            far = np.linalg.norm(first[:, :2] - second[:, :2], axis=1)
            points += list(~(far <= max(MOVE, DIAGONAL * np.hypot(*(a[i, 2:4] - a[i, :2])))))  # A NaN is far.
    lost = np.isfinite(cpu).all(axis=(1, 2)) & ~np.isfinite(other).all(axis=(1, 2))
    result = {
        "pairs": len(boxes),
        "one_side": alone,
        "bad_detections": int(sum(boxes)) + alone,
        "bad_keypoints": f"{int(sum(points))} of {len(points)}",
        "score": float(np.mean(scores)) if scores else 0.0,
        "keypoint_score": float(np.mean(point_scores)) if point_scores else 0.0,
        "lost_inputs": int(lost.sum()),
    }
    # `<=` and not `>`: a mean that is a NaN fails.
    result["good"] = bool(
        boxes
        and result["score"] <= SCORE_MEAN
        and result["keypoint_score"] <= SCORE_MEAN
        and result["bad_detections"] <= SHARE * (len(boxes) + alone)
        and sum(points) <= SHARE * len(points)
        and not lost.any()
    )
    return result


def check_size(family, root: Path, size: str, images: np.ndarray) -> bool:
    files = {precision: root / family.SIDECAR_FOLDER / onnx_name(family, size, precision) for precision in EPS}
    largest = max(largest_value(files["fp32"], images[start : start + BATCH]) for start in range(0, len(images) - BATCH + 1, BATCH))
    all_good = largest <= HALF_LIMIT / 2
    print(json.dumps({"size": size, "largest": largest, "limit": HALF_LIMIT / 2, "good": all_good}), flush=True)
    cpu, _ = run(files["fp32"], "cpu", images)
    full = {}
    for precision in ("fp32", "fp16"):
        for provider in EPS[precision]:
            try:
                rows, facts = run(files[precision], provider, images)
                if precision == "fp32":
                    full[provider] = rows
                result = judge(cpu if precision == "fp32" else full[provider], rows, cpu)
                result["good"] &= provider == "directml" or not facts["cpu_nodes"]
            except Exception as error:  # Report each file and each EP, also after a failure.
                result, facts = {"good": False, "error": f"{type(error).__name__}: {error}"[:300]}, {}
            all_good &= result["good"]
            print(json.dumps({"size": size, "precision": precision, "provider": provider, **result, **facts}), flush=True)
    return all_good


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    args = parser.parse_args()
    good = [check_size(args.family, args.root, size, np.load(args.upstream / f"{args.family.MODEL_ID}-inputs.npy")) for size in args.sizes]
    sys.exit(not all(good))


if __name__ == "__main__":
    main()
