"""Check the complete export of a family with a stand-in for its published checkpoint. pytest does not collect this file.

    <python of export-env> tests/check_exporter.py export <family> <checkpoint> <pictures> <work>
    <python with skellytracker> tests/check_exporter.py host <family> <checkpoint> <pictures> <work> [provider]

`export` makes the files two times, copies them to the export root and runs LibreYOLO. `host` writes the sidecar, runs each
file in skellytracker and compares, and checks that a batch of 1, 2 and 6 from the batch conversion gives the same numbers as
a file that was exported with that batch. The checkpoint must have the size n.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from libreyolo_exporter.families import BATCH, BATCHES, PRECISIONS, load_family, onnx_name, sidecar_path  # noqa: E402


def export(family, checkpoint: Path, pictures: Path, work: Path) -> None:
    from libreyolo_exporter.export.convert import go_offline
    from libreyolo_exporter.export.finalize import finalize
    from libreyolo_exporter.export.raw_export import export_size
    from libreyolo_exporter.parity.upstream import run as run_upstream

    go_offline()
    name, _ = family.CHECKPOINTS["n"]
    (work / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copy(checkpoint, work / "checkpoints" / name)
    family.CHECKPOINTS["n"] = (name, hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    for run in ("a", "b"):
        (work / run).mkdir(exist_ok=True)
        export_size(family, "n", work / "checkpoints", work / run)
    print(finalize(family, [work / "a", work / "b"], work / "exports", "0" * 40, ("n",)))

    run_upstream(family, "n", work / "checkpoints", pictures, work)


def host(family, pictures: Path, work: Path, provider: str) -> None:
    import onnxruntime
    from skellytracker.core.detectors.generic.batch_conversion import model_batch_convert
    from skellytracker.core.model_spec.loader import load_sidecar

    from libreyolo_exporter.export.compare import LIMITS
    from libreyolo_exporter.export.graph import ends
    from libreyolo_exporter.parity.host import compare_size, open_detector
    from libreyolo_exporter.sidecar.writer import write_sidecar

    root = work / "exports"
    print(write_sidecar(family, root))
    sidecar = load_sidecar(sidecar_path(family, root), root)
    bad = []
    for precision in PRECISIONS:
        for batch in (1, BATCH, 6):
            detector, _ = open_detector(sidecar, root, family, "n", precision, provider, batch)
            result = compare_size(detector, work / f"{family.MODEL_ID}-n.npz", pictures, batch)
            print(precision, batch, json.dumps(result), flush=True)
            near = all(result[kind] <= limit for kind, limit in LIMITS[precision].items())
            if not result["detections"] or result["missing"] or result["extra"] or not near:
                bad.append((precision, batch))
        source = root / family.SIDECAR_FOLDER / onnx_name(family, "n", precision)
        for batch in set(BATCHES) - {BATCH}:
            exported = root / "verification" / family.MODEL_ID / onnx_name(family, "n", precision, batch)
            images = np.random.default_rng(0).random(ends(exported)[0], dtype=np.float32)
            files = (exported.read_bytes(), model_batch_convert(source, source_batch=BATCH, target_batch=batch))
            a, b = (onnxruntime.InferenceSession(f, providers=["CPUExecutionProvider"]).run(None, {"images": images})[0] for f in files)
            print(precision, "conversion to", batch, "largest difference", float(np.abs(a - b).max()), flush=True)
            if not np.array_equal(a, b):
                bad.append((precision, "conversion", batch))
    print(f"failed: {bad}" if bad else "all checks passed")
    sys.exit(bool(bad))


def main() -> None:
    step, name, checkpoint, pictures, work, *last = sys.argv[1:]
    family, work = load_family(name), Path(work).resolve()
    if step == "export":
        export(family, Path(checkpoint), Path(pictures), work)
    else:
        host(family, Path(pictures), work, last[0] if last else "cpu")


if __name__ == "__main__":
    main()
