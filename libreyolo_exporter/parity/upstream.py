"""Write what LibreYOLO finds in each picture of a folder. Run it in the environment of export-env/, before `host`:

    uv run --project export-env --no-sync python -m libreyolo_exporter.parity.upstream \\
        --family libreyolo26_pose --checkpoints <folder> --pictures <folder> --out temp/parity --sizes n
"""

import argparse
from pathlib import Path

import numpy as np

from libreyolo_exporter.export.checkpoint import build_network, read_checkpoint
from libreyolo_exporter.export.compare import Original
from libreyolo_exporter.export.convert import go_offline
from libreyolo_exporter.families import MIN_SCORE, SIZES, load_family

SUFFIXES = (".jpg", ".jpeg", ".png")


def pictures(folder: Path) -> list[Path]:
    found = sorted(path for path in folder.iterdir() if path.suffix.lower() in SUFFIXES)
    if not found:
        raise SystemExit(f"{folder} has no picture")
    return found


def main() -> None:
    import cv2

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--pictures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument("--score", type=float, default=MIN_SCORE)
    args = parser.parse_args()
    go_offline()
    args.out.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        checkpoint = read_checkpoint(args.checkpoints / args.family.CHECKPOINTS[size][0])
        original = Original(checkpoint, build_network(checkpoint))
        rows = {}
        for path in pictures(args.pictures):
            picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
            rows[path.name] = original.detect(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), args.score)
        target = args.out / f"{args.family.MODEL_ID}-{size}.npz"
        np.savez_compressed(target, score=args.score, side=checkpoint.image_size, **{f"rows/{name}": value for name, value in rows.items()})
        print(target, len(rows), "pictures,", sum(map(len, rows.values())), "detections")


if __name__ == "__main__":
    main()
