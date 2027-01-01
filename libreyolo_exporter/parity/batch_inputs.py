"""Write input B of the batch-conversion check of the workflow: six prepared pictures for each size.

They come from photos, so keep them out of git and out of the bundle, and give their folder to `batch --inputs`. The bundle gets
`inputs.yaml` with this script and the SHA-256 of each file, so that a reviewer can make the same bytes. Commit this script first:

    uv run python -m libreyolo_exporter.parity.batch_inputs --family libreyolo26_detect --root exports --pictures <folder> \\
        --out temp/batch-inputs/libreyolo26 --bundle payloads/libreyolo26/batch

The pictures are the first six of the folder, by name. The parity run uses the same folder.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import yaml

from libreyolo_exporter.families import load_family, sidecar_path

REPO = Path(__file__).parents[2]
ITEMS = 6  # the largest verification batch


def code_commit() -> str:
    """The commit of this code, for a record. The code and its lock must be as in the commit."""

    def git(*words: str) -> str:
        return subprocess.run(["git", *words], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    if changed := git("status", "--porcelain", "--", "libreyolo_exporter/parity", "libreyolo_exporter/families", "pyproject.toml", "uv.lock"):
        raise RuntimeError(f"commit the code before a run that records its commit:\n{changed}")
    return git("rev-parse", "HEAD")


def write_inputs(family, root: Path, pictures: Path, out: Path, bundle: Path) -> None:
    import cv2
    from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor
    from skellytracker.core.model_spec.loader import load_sidecar

    commit = code_commit()
    sidecar = load_sidecar(sidecar_path(family, root), root)
    images = [cv2.imread(str(path)) for path in sorted(pictures.glob("*.png"))[:ITEMS]]
    if len(images) < ITEMS:
        raise ValueError(f"{pictures} has fewer than {ITEMS} pictures")
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for size in sidecar.sizes:
        path = out / f"{size}.npy"
        np.save(path, BatchPreprocessor(sidecar, size, "fp32").preprocess(images)[0])
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    script = {
        "repository": "https://github.com/domisjustanumber/LibreYOLO-Exporter",
        "commit": commit,
        "path": Path(__file__).relative_to(REPO).as_posix(),
    }
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "inputs.yaml").write_text(yaml.safe_dump({"script": script, "sha256": hashes}, sort_keys=False), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    for name in ("--root", "--pictures", "--out", "--bundle"):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    write_inputs(args.family, args.root, args.pictures, args.out, args.bundle)


if __name__ == "__main__":
    main()
