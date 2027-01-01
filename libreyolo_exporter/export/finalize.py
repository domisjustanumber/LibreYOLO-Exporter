"""Copy the files of two equal export runs into the export root, and write their lineage record.

    uv run python -m libreyolo_exporter.export.finalize --family libreyolo26_detect --runs temp/a temp/b \\
        --root exports --commit <commit of the export code>

The batch 3 files go to the sidecar folder. The other batches, which only verify the batch conversion, go to
<root>/verification/<model_id>/. The record <root>/lineage/<model_id>.json is in git, the ONNX files are not.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import onnx

from libreyolo_exporter.families import BATCH, BATCHES, PRECISIONS, SIZES, UPSTREAM, load_family, onnx_name

# What the export changes in the network of LibreYOLO, and how it makes an fp16 file. The two are the same for each file.
GRAPH_CHANGES = [{"change": "output_rows", "decision": "D3TV"}]
POOL_CHANGE = {"change": "maximum_in_place_of_pool", "decision": "1BZ2"}  # the size n has no such pool
FP16 = {"tool": "libreyolo ExportWrapper.half()", "version": UPSTREAM["version"], "float32": "the boxes, the scores, the keypoints, the input and the output"}
CHECKPOINT_URL = "https://huggingface.co/LibreYOLO/{repo}/resolve/main/{file}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(family, runs: list[Path], root: Path, commit: str, sizes=SIZES) -> Path:
    if len({run.resolve() for run in runs}) < 2:
        raise ValueError("the two runs are one folder")
    # Check all files before the first copy: a refused run changes no file of the export root.
    exports = {onnx_name(family, s, p, b): (s, p, b) for s in sizes for p in PRECISIONS for b in BATCHES}
    if different := [name for name in exports if len({_sha256(run / name) for run in runs}) != 1]:
        raise ValueError(f"these files are different in the two runs: {different}")
    facts = {size: json.loads((runs[0] / f"{family.MODEL_ID}-{size}.json").read_text(encoding="utf-8")) for size in sizes}
    classes = facts[sizes[0]]["classes"]
    if any(fact["classes"] != classes or fact["upstream"] != UPSTREAM for fact in facts.values()):
        raise ValueError("the sizes do not have the same classes, or another release of LibreYOLO made them")
    files = []
    for name, (size, precision, batch) in exports.items():
        folder = root / (family.SIDECAR_FOLDER if batch == BATCH else f"verification/{family.MODEL_ID}")
        folder.mkdir(parents=True, exist_ok=True)
        path = Path(shutil.copy2(runs[0] / name, folder / name))
        model = onnx.load(path)
        checkpoint = facts[size]["checkpoint"]
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": size,
                "precision": precision,
                "batch": batch,
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                "checkpoint": {"url": CHECKPOINT_URL.format(repo=Path(checkpoint).stem, file=checkpoint), "sha256": facts[size]["sha256"]},
                "export_tool": f"{model.producer_name} {model.producer_version}",
                "opset": model.opset_import[0].version,
                "ir_version": model.ir_version,
                "graph_changes": GRAPH_CHANGES if size == "n" else [*GRAPH_CHANGES, POOL_CHANGE],
                "fp16_conversion": FP16 if precision == "fp16" else None,
                "published": None,  # The verdict of the batch-conversion check sets it.
            }
        )
    record = {"model_id": family.MODEL_ID, "source_commit": commit, "upstream": UPSTREAM, "classes": classes, "files": files}
    path = root / "lineage" / f"{family.MODEL_ID}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--runs", required=True, nargs=2, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    args = parser.parse_args()
    print(finalize(args.family, args.runs, args.root, args.commit, args.sizes))


if __name__ == "__main__":
    main()
