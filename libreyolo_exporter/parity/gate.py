"""The gate on the reference files, and the comparison with the original (`parity.md` of skellyspecs), on the CPU.

    uv run python -m libreyolo_exporter.parity.gate pictures --image-list <parity-images.yaml> --images <folder of val2017> \\
        --work temp/gate
    uv run python -m libreyolo_exporter.parity.gate files --family libreyolo26_pose --root exports --work temp/gate
    (`reference`, in export-env/)
    uv run python -m libreyolo_exporter.parity.gate check --family libreyolo26_pose \\
        --image-list <parity-images.yaml> --work temp/gate --out payloads/libreyolo26-coco17/parity

`files` runs each ONNX file alone and in skellytracker. `check` compares and prints one line of JSON for each file. It writes the
folder `parity/` only when each file passes, and it needs the code as in a commit. `--report` writes nothing in `--out`.
No limit here comes from a result. They are the limits of skellyspecs ADR-MJ9R, ADR-2XB7, ADR-NHS9 and ADR-V59Y. An accepted step can
add or remove a detection (ADR-DAB4). A detection that no accepted step explains fails.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from libreyolo_exporter.families import BATCH, FIELDS, INPUT, MIN_SCORE, NMS_SCORE_THRESHOLD, OUTPUT, POINT_FIELDS, PRECISIONS, SIZES, UPSTREAM
from libreyolo_exporter.families import load_family, onnx_name, sidecar_path
from libreyolo_exporter.parity.host import open_detector, rows_of
from libreyolo_exporter.parity.pairs import clear_difference, compare, kinds_of, largest, overlaps, point_95

REPO = Path(__file__).parents[2]
SEED = 0
POSITIONS = ("box", "keypoint")
RAW_LIMIT = {"fp32": {"box": 0.05, "score": 0.0001}, "fp16": {"box": 1.0, "score": 0.002}}
EXPORT_LIMIT = {"fp32": {"position": 0.05, "score": 0.001}, "fp16": {"position": 1.0, "score": 0.01}}
# The standard set has no downscale, no resize with a rounded size and no picture with no detection.
MADE = {
    "flat_gray": {"op": "flat", "size": [64, 48], "value": 114},
    "down_half": {"op": "resize", "from": ["coco_000000001000"], "size": [1280, 721]},
    "down_above_half": {"op": "resize", "from": ["coco_000000000885"], "size": [1000, 667]},
    "down_portrait_below_half": {"op": "resize", "from": ["coco_000000077460"], "size": [666, 1000]},
    "up_below_half": {"op": "resize", "from": ["coco_000000292225"], "size": [500, 333]},
    "crop_bottom": {"op": "crop", "from": ["coco_000000064084"], "box": [0, 0, 640, 327]},
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_images(image_list: Path) -> list[dict]:
    import yaml

    listed = yaml.safe_load(image_list.read_text(encoding="utf-8"))
    return [{"key": one["key"], "source": listed["source"], "id": one["id"], "sha256": one["sha256"], "stop_gap": True} for one in listed["images"]]


def read_pictures(image_list: Path, folder: Path) -> dict[str, np.ndarray]:
    """The standard pictures of val2017, and the pictures made from them, as BGR."""
    import cv2

    found = {}
    for entry in dataset_images(image_list):
        data = (folder / f"{entry['id']:012d}.jpg").read_bytes()
        if sha256(data) != entry["sha256"]:
            raise SystemExit(f"{entry['key']}: the file is not that of the list")
        found[entry["key"]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    for key, recipe in MADE.items():
        if recipe["op"] == "flat":
            width, height = recipe["size"]
            found[key] = np.full((height, width, 3), recipe["value"], np.uint8)
        elif recipe["op"] == "crop":
            x1, y1, x2, y2 = recipe["box"]
            found[key] = found[recipe["from"][0]][y1:y2, x1:x2].copy()
        else:
            found[key] = cv2.resize(found[recipe["from"][0]], recipe["size"], interpolation=cv2.INTER_AREA)
    return found


def write_pictures(args) -> None:
    args.work.mkdir(parents=True, exist_ok=True)
    np.savez(args.work / "pictures.npz", **read_pictures(args.image_list, args.images))


def run_files(args) -> None:
    import onnxruntime
    from skellytracker.core.detectors.generic.inference import run_batches
    from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor
    from skellytracker.core.model_spec.loader import load_sidecar

    family, pictures = args.family, dict(np.load(args.work / "pictures.npz"))
    sidecar = load_sidecar(sidecar_path(family, args.root), args.root)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = args.threads
    for size in args.sizes:
        found = {}
        for precision in PRECISIONS:
            # Each picture has its own shape, and the tensors have one.
            tensors = np.concatenate([BatchPreprocessor(sidecar, size, precision).preprocess([picture])[0].copy() for picture in pictures.values()])
            path = args.root / family.SIDECAR_FOLDER / onnx_name(family, size, precision)
            session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            room = np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)
            full = np.concatenate([tensors, room])
            rows = np.concatenate([session.run([OUTPUT], {INPUT: full[i : i + BATCH]})[0] for i in range(0, len(full), BATCH)])
            detector, _ = open_detector(sidecar, args.root, family, size, precision, "cpu", BATCH, args.threads)
            package = run_batches(detector.session, sidecar, tensors)[OUTPUT]
            results = detector.detect(list(pictures.values()))
            for index, key in enumerate(pictures):
                found[f"{key}/tensor"] = tensors[index]
                found[f"{key}/{precision}_rows"] = rows[index]
                found[f"{key}/{precision}_raw_difference"] = np.abs(package[index] - rows[index]).max(axis=0)
                found[f"{key}/{precision}_package"] = rows_of(results[index])
        np.savez(args.work / f"{family.MODEL_ID}-{size}.files.npz", threads=args.threads, onnx_runtime=onnxruntime.__version__, **found)
        print(family.MODEL_ID, size, "files", flush=True)


def raw_kinds(columns: int) -> np.ndarray:
    """The kind of each column. The class index has no kind, so it takes the smallest limit: that of a score."""
    return np.array(["box"] * 4 + ["score"] * 2 + ["keypoint", "keypoint", "keypoint_score"] * ((columns - len(FIELDS)) // len(POINT_FIELDS)))


def scale_of(picture: np.ndarray, side: int) -> tuple[float, float]:
    """Model-input pixels for each pixel of the picture, in x and in y: the rounded sizes of the resize."""
    height, width = picture.shape[:2]
    ratio = min(side / height, side / width)
    return round(width * ratio) / width, round(height * ratio) / height


def crossing(found: list[dict], lows: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """The largest score difference of the rows that the export error moves across the limit: each row against the same row of the
    other side, which is below the limit."""
    worst = 0.0
    for one, (reference_low, rows_low) in zip(found, lows, strict=True):
        for alone, other in zip(one["alone"], (rows_low, reference_low), strict=True):
            for row in alone:
                overlap = overlaps(row[None], other.astype(np.float64))[0]
                if len(overlap) and overlap.max() > 0.5:
                    worst = max(worst, abs(row[4] - float(other[overlap.argmax(), 4])))
    return worst


def check_file(rows: dict, pictures: dict, scales: dict, precision: str, side: int) -> dict:
    """Judge one file. `rows` has the arrays of the two steps."""
    keys = list(pictures)

    def between(a: str, b: str, some: list[str] = keys) -> list[dict]:
        return [compare(rows[f"{key}/{a}"], rows[f"{key}/{b}"], scales[key]) for key in some]

    dataset = [key for key in keys if key not in MADE]
    failures, package = [], f"{precision}_package"
    error = between("accepted", precision)
    limit = largest(error)
    limit["score"] = max(limit["score"], crossing(error, [(rows[f"{key}/accepted_low"], rows[f"{key}/{precision}_low"]) for key in keys]))

    # The gate: the package against the reference, with no margin. A coordinate has one float32 step, because LibreYOLO uses float32.
    step = float(np.spacing(np.float32(side)))
    against = between("accepted", package)
    measured = largest(against)
    failures += [f"gate: {kind} {value} is above {limit[kind]}" for kind, value in measured.items() if not value <= limit[kind] + (step if kind in POSITIONS else 0)]
    for key, one in zip(keys, against, strict=True):
        for row in np.concatenate(one["alone"]):
            if not min(abs(row[4] - MIN_SCORE), abs(row[4] - NMS_SCORE_THRESHOLD)) <= limit["score"]:
                failures.append(f"gate: {key}: only one side has a row with the score {row[4]}")
    raw = np.max([rows[f"{key}/{precision}_raw_difference"] for key in keys], axis=0)
    raw_limit = {kind: RAW_LIMIT[precision]["box" if kind in POSITIONS else "score"] for kind in limit}
    kinds = raw_kinds(len(raw))
    failures += [f"gate: a raw {kind} differs by {raw[kinds == kind].max()}" for kind in limit if not raw[kinds == kind].max() <= raw_limit[kind]]

    # The comparison with the original, items 1 and 2.
    values = limit if precision == "fp32" else {kind: point_95(v) for kind, v in kinds_of(between("accepted", precision, dataset)).items()}
    bounds = EXPORT_LIMIT[precision]
    failures += [f"export error: {kind} {value}" for kind, value in values.items() if not value <= bounds["position" if kind in POSITIONS else "score"]]

    # Item 3: the clear difference, against LibreYOLO as it is. The score is compared with the same score of LibreYOLO (ADR-110M).
    clear = {name: clear_difference(between("same_score", package, some)) for name, some in (("dataset", dataset), ("all", keys))}
    failures += [f"clear difference over the pictures '{name}'" for name, one in clear.items() if not one["passes"]]
    return {
        "precision": precision, "detections": sum(len(rows[f"{key}/accepted"]) for key in keys), "final_limit": limit, "measured": measured,
        "one_side": sum(len(side) for one in against for side in one["alone"]), "export_error": values, "largest": largest(error),
        "clear_difference": clear, "raw_limit": raw_limit, "failures": failures,
    }  # fmt: skip


def accepted_effect(rows: dict, scales: dict) -> dict:
    """`accepted` against `final`: the effect of all accepted steps together.

    `score` compares two scores of LibreYOLO for each row of `final`: the class score and the score that it reports. `one_side` names
    each detection that only one side has. Its `step` is None when the step "one class for each cell" alone does not cause it.
    """
    found = {key: compare(rows[f"{key}/same_score"], rows[f"{key}/accepted"], scale) for key, scale in scales.items()}
    scores = np.concatenate([np.abs(rows[f"{key}/same_score"][:, 4] - rows[f"{key}/final"][:, 4]) for key in scales])
    one_side = []
    for key, one in found.items():
        alone = compare(rows[f"{key}/final"], rows[f"{key}/one_class"], scales[key])["alone"]
        for side, mine, causes in zip(("LibreYOLO", "accepted"), one["alone"], alone, strict=True):
            for row in mine:
                caused = len(causes) and overlaps(row[None], causes).max() > 0.9
                one_side.append({"picture": key, "side": side, "class": int(row[5]), "box": [round(float(v), 2) for v in row[:4]],
                                 "score": round(float(row[4]), 4), "step": "one class for each cell" if caused else None})  # fmt: skip
    return {"largest": largest(list(found.values())), "score": [float(scores.mean()), float(scores.max())],
            "detections": [sum(len(rows[f"{key}/{name}"]) for key in scales) for name in ("final", "accepted")], "one_side": one_side}  # fmt: skip


def stored(rows: dict, keys: list[str], precision: str) -> dict[str, np.ndarray]:
    """The arrays of one file."""
    arrays, choice = {}, np.random.default_rng(SEED)
    for key in keys:
        raw = rows[f"{key}/{precision}_rows"]
        order = np.argsort(-raw[:, 4], kind="stable")
        chosen = order[:100]
        if raw.shape[1] == len(FIELDS):
            chosen = np.concatenate([chosen, choice.choice(order[100:], 200, replace=False)])
        arrays |= {f"{key}__raw_rows": chosen.astype(np.int32), f"{key}__raw_{OUTPUT}": raw[chosen]}
        for name in ("final", "accepted"):
            found = rows[f"{key}/{name}"]
            arrays |= {f"{key}__{name}_boxes": found[:, :4], f"{key}__{name}_scores": found[:, 4], f"{key}__{name}_classes": found[:, 5].astype(np.int32)}
            if raw.shape[1] > len(FIELDS):
                points = found[:, len(FIELDS) :].reshape(len(found), (raw.shape[1] - len(FIELDS)) // len(POINT_FIELDS), len(POINT_FIELDS))
                arrays |= {f"{key}__{name}_row_keypoints": points[..., :2], f"{key}__{name}_row_keypoint_scores": points[..., 2]}
    return arrays


def code_commit() -> str:
    """The commit of this code. The code must be as in the commit."""

    def git(*words: str) -> str:
        return subprocess.run(["git", *words], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    if changed := git("status", "--porcelain", "--", "libreyolo_exporter", "pyproject.toml", "uv.lock", "export-env"):
        raise SystemExit(f"commit the code before a run that records its commit:\n{changed}")
    return git("rev-parse", "HEAD")


def check(args) -> None:
    import yaml

    commit = None if args.report else code_commit()
    pictures, good, files, arrays, version = dict(np.load(args.work / "pictures.npz")), True, [], {}, ""
    for size in args.sizes:
        rows = {}
        for part in ("files", "upstream"):
            rows |= dict(np.load(args.work / f"{args.family.MODEL_ID}-{size}.{part}.npz"))
        version, side = str(rows["onnx_runtime"]), rows[f"{next(iter(pictures))}/tensor"].shape[-1]
        scales = {key: scale_of(picture, side) for key, picture in pictures.items()}
        effect = accepted_effect(rows, scales)
        print(json.dumps({"size": size, "accepted_steps": effect}), flush=True)
        good &= not any(row["step"] is None for row in effect["one_side"])
        for precision in PRECISIONS:
            result = check_file(rows, pictures, scales, precision, side)
            print(json.dumps({"size": size, **result}), flush=True)
            good &= not result["failures"]
            name = f"{size}.{precision}.npz"
            inputs = {key: sha256(rows[f"{key}/tensor"].tobytes()) for key in pictures}
            files.append({"path": name, "raw_limit": {OUTPUT: result["raw_limit"]}, "final_limit": result["final_limit"], "inputs": inputs})
            if good:
                arrays[name] = stored(rows, list(pictures), precision)
    print("pass" if good else "FAIL", flush=True)
    if args.report or not good:
        sys.exit(not good)
    args.out.mkdir(parents=True, exist_ok=True)
    for item in files:
        np.savez_compressed(args.out / item["path"], **arrays[item["path"]])
        item["sha256"] = sha256((args.out / item["path"]).read_bytes())
    made = [{"key": key, "made": recipe, "pixels_sha256": sha256(pictures[key].tobytes()), "stop_gap": True} for key, recipe in MADE.items()]
    manifest = {
        "parity_format": 2, "exporter": "LibreYOLO-Exporter", "commit": commit, "script": Path(__file__).relative_to(REPO).as_posix(),
        "upstream": {key: UPSTREAM[key] for key in ("library", "version")}, "onnx_runtime": version, "seed": SEED,
        "images": dataset_images(args.image_list) + made, "files": files,
    }  # fmt: skip
    (args.out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(required=True)
    for name, run, paths in (
        ("pictures", write_pictures, ("--image-list", "--images", "--work")),
        ("files", run_files, ("--root", "--work")),
        ("check", check, ("--image-list", "--work", "--out")),
    ):
        step = steps.add_parser(name)
        step.set_defaults(run=run)
        for path in paths:
            step.add_argument(path, required=True, type=Path)
        if name != "pictures":
            step.add_argument("--family", required=True, type=load_family)
            step.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
        if name == "files":
            step.add_argument("--threads", type=int, default=3)
        if name == "check":
            step.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
