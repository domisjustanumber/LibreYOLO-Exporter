"""Write the sidecar of a family from its batch 3 ONNX files, and load it with skellytracker.

    uv run python -m libreyolo_exporter.sidecar.writer --family libreyolo26_detect --root exports

The files must be in the sidecar folder of the family, under the export root.
"""

import argparse
import json
import tempfile
import tomllib
from pathlib import Path

from libreyolo_exporter.families import PRECISIONS, load_family, onnx_name, sidecar_path
from libreyolo_exporter.sidecar.build import build_sidecar, sidecar_bytes


def write_sidecar(family, root: Path) -> Path:
    """Write the sidecar under the export root. When skellytracker refuses it, the sidecar of the last run stays."""
    from skellytracker.core.model_spec.loader import load_sidecar

    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lineage = json.loads((root / "lineage" / f"{family.MODEL_ID}.json").read_text(encoding="utf-8"))
    folder = root / family.SIDECAR_FOLDER
    sizes = [size for size in family.CHECKPOINTS if (folder / onnx_name(family, size, "fp32")).is_file()]
    data = sidecar_bytes(
        build_sidecar(
            {size: {p: folder / onnx_name(family, size, p) for p in PRECISIONS} for size in sizes},
            source={"name": project["name"], "version": project["version"]},
            model_id=family.MODEL_ID,
            display_name=family.DISPLAY_NAME,
            license={"model": family.WEIGHTS_LICENSE, "training_data": family.TRAINING_DATA},
            classes=lineage["classes"],
            points=family.POINTS or None,
            landmark_schema=family.LANDMARK_SCHEMA,
            skeletons=family.SKELETONS,
        )
    )
    with tempfile.TemporaryDirectory() as scratch:
        # The spec gives the name of the file, so the draft has it in a root of its own.
        draft = sidecar_path(family, Path(scratch))
        draft.parent.mkdir(parents=True)
        draft.write_bytes(data)
        load_sidecar(draft, scratch)
    path = sidecar_path(family, root)
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(write_sidecar(args.family, args.root))


if __name__ == "__main__":
    main()
