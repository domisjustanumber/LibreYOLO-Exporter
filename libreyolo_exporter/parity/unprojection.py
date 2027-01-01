"""Show that only the scale of the unprojection separates LibreYOLO from skellytracker. Run it after `upstream`:

    uv run python -m libreyolo_exporter.parity.unprojection --family libreyolo26_pose --root exports \\
        --pictures <folder> --upstream temp/parity-0.25

LibreYOLO divides both axes by one scale. The sidecar spec divides each axis by its own scale, from the rounded size of the resize.
The script changes the positions of LibreYOLO to the scales of the spec, and compares again. `pixels` is the largest difference in
pixels of the model input before the change, and `pixels_same_scale` after it. `affected` counts the pictures with a rounded size.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from libreyolo_exporter.families import BATCH, FIELDS, POINT_FIELDS, SIZES, load_family, sidecar_path
from libreyolo_exporter.parity.host import match, open_detector, rows_of


def to_spec_scale(rows: np.ndarray, width: int, height: int, side: int) -> np.ndarray:
    """Rows of LibreYOLO with each position divided by the scale of its axis. The padding is off already."""
    ratio = min(side / height, side / width)
    factors = [limit * ratio / max(1, round(limit * ratio)) for limit in (width, height)]
    rows = rows.astype(np.float64)
    for axis, (factor, limit) in enumerate(zip(factors, (width, height), strict=True)):
        columns = [axis, axis + 2, *range(len(FIELDS) + axis, rows.shape[1], len(POINT_FIELDS))]
        rows[:, columns] = np.clip(rows[:, columns] * factor, 0, limit)
    return rows


def main() -> None:
    import cv2
    from skellytracker.core.model_spec.loader import load_sidecar

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pictures", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    args = parser.parse_args()
    sidecar = load_sidecar(sidecar_path(args.family, args.root), args.root)
    for size in args.sizes:
        detector, _ = open_detector(sidecar, args.root, args.family, size, "fp32", "cpu", BATCH)
        data = np.load(args.upstream / f"{args.family.MODEL_ID}-{size}.npz")
        side, limit = int(data["side"]), float(data["score"])
        names = [key.removeprefix("rows/") for key in data.files if key.startswith("rows/")]
        result = {"size": size, "pictures": len(names), "affected": 0, "pixels": 0.0, "pixels_same_scale": 0.0, "missing": 0, "extra": 0}
        for start in range(0, len(names), BATCH):
            group = names[start : start + BATCH]
            images = [cv2.imread(str(args.pictures / name), cv2.IMREAD_COLOR) for name in group]
            for name, image, found in zip(group, images, detector.detect(images, min_score=limit), strict=True):
                theirs, ours, (height, width) = data[f"rows/{name}"], rows_of(found), image.shape[:2]
                same, scale = to_spec_scale(theirs, width, height, side), side / max(height, width)
                result["affected"] += bool(len(theirs)) and not np.allclose(same, theirs, rtol=0, atol=1e-3)
                before, after = match(theirs, ours, scale), match(same, ours, scale)
                result["pixels"] = max(result["pixels"], before["pixels"])
                result["pixels_same_scale"] = max(result["pixels_same_scale"], after["pixels"])
                for key in ("missing", "extra"):
                    result[key] += after[key]
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
