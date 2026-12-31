"""Write what LibreYOLO finds in each picture of a folder. Run it in the environment of export-env/, before `host`:

    uv run --project export-env --no-sync python -m libreyolo_exporter.parity.upstream \\
        --family libreyolo26_pose --checkpoints <folder> --pictures <folder> --out temp/parity --sizes n
"""

import argparse
from pathlib import Path

import numpy as np

from libreyolo_exporter.export.checkpoint import build_network, read_checkpoint
from libreyolo_exporter.export.compare import Original, prepare, read_picture
from libreyolo_exporter.export.convert import go_offline
from libreyolo_exporter.families import MIN_SCORE, SIZES, load_family

SUFFIXES = (".jpg", ".jpeg", ".png")


def pictures(folder: Path) -> list[Path]:
    found = sorted(path for path in folder.iterdir() if path.suffix.lower() in SUFFIXES)
    if not found:
        raise SystemExit(f"{folder} has no picture")
    return found


def run(family, size: str, checkpoints: Path, folder: Path, out: Path, score: float = MIN_SCORE) -> Path:
    """Write the detections of LibreYOLO in each picture of `folder`."""
    checkpoint = read_checkpoint(checkpoints / family.CHECKPOINTS[size][0])
    original = Original(checkpoint, build_network(checkpoint))
    images = {path.name: read_picture(path) for path in pictures(folder)}
    rows = {f"rows/{name}": original.detect(image, score) for name, image in images.items()}
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{family.MODEL_ID}-{size}.npz"
    np.savez_compressed(target, score=score, side=original.side, **rows)
    np.save(out / f"{family.MODEL_ID}-inputs.npy", np.stack([prepare(image, original.side) for image in images.values()]))  # for `gpu`
    print(target, len(rows), "pictures,", sum(map(len, rows.values())), "detections", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--pictures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument("--score", type=float, default=MIN_SCORE)
    args = parser.parse_args()
    go_offline()
    for size in args.sizes:
        run(args.family, size, args.checkpoints, args.pictures, args.out, args.score)


if __name__ == "__main__":
    main()
