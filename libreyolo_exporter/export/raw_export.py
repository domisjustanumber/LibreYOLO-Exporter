"""Export the published checkpoints of a family. Run it two times, each time with another folder. `finalize` compares the two.

    uv run --project export-env --no-sync python -m libreyolo_exporter.export.raw_export \\
        --family libreyolo26_detect --checkpoints <folder> --out temp/a

The first export of a checkpoint stops, and shows its SHA-256. Compare the value with the page of the file on Hugging Face,
then write it in the module of the family.
"""

import argparse
import hashlib
import json
from pathlib import Path

from libreyolo_exporter.export.checkpoint import build_network, read_checkpoint
from libreyolo_exporter.export.convert import convert, go_offline
from libreyolo_exporter.families import BATCHES, IMAGE_SIZE, PRECISIONS, SIZES, UPSTREAM, load_family


def export_size(family, size: str, checkpoints: Path, out: Path, precisions=PRECISIONS, batches=BATCHES, image_size: int = IMAGE_SIZE) -> Path:
    """Write the ONNX files of one size, and a JSON file with the facts that `finalize` needs."""
    name, expected = family.CHECKPOINTS[size]
    sha256 = hashlib.sha256((checkpoints / name).read_bytes()).hexdigest()
    if sha256 != expected:
        raise SystemExit(f"{name}: its SHA-256 is {sha256}, and the family says {expected}")
    checkpoint = read_checkpoint(checkpoints / name)
    if (checkpoint.task, checkpoint.size, checkpoint.keypoints) != (family.TASK, size, len(family.POINTS)):
        raise SystemExit(f"{name}: not a {family.TASK} model of size {size} with {len(family.POINTS)} keypoints")
    network = build_network(checkpoint)
    for batch in batches:
        for path in convert(checkpoint, network, out, f"{family.MODEL_ID}-{size}", precisions=precisions, batch=batch, image_size=image_size).values():
            print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    facts = out / f"{family.MODEL_ID}-{size}.json"
    facts.write_text(json.dumps({"checkpoint": name, "sha256": sha256, "upstream": UPSTREAM, "classes": checkpoint.classes}, indent=2), encoding="utf-8")
    return facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument("--precisions", nargs="+", default=PRECISIONS, choices=PRECISIONS)
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES, choices=BATCHES)
    args = parser.parse_args()
    go_offline()
    for size in args.sizes:
        export_size(args.family, size, args.checkpoints, args.out, args.precisions, args.batches)


if __name__ == "__main__":
    main()
