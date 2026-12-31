"""Convert one checkpoint of LibreYOLO26 to ONNX files: a published checkpoint, or one that a user trained."""

import os
import tempfile
from pathlib import Path

from libreyolo_exporter.export.checkpoint import Checkpoint
from libreyolo_exporter.families import BATCH, INPUT, OPSET, OUTPUT, PRECISIONS, file_name


def go_offline() -> None:
    """Call it before the first import of libreyolo. The step needs no file of the web, so a library must not get one."""
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def convert(
    checkpoint: Checkpoint, network, out: Path, stem: str, *, precisions: tuple[str, ...] = PRECISIONS, batch: int = BATCH, image_size: int | None = None
) -> dict[str, Path]:
    """Write one ONNX file for each precision. `network` comes from `build_network`, and does not change.

    The input and the output are float32 in each file.
    """
    import torch

    from libreyolo_exporter.export.graph import clean
    from libreyolo_exporter.export.network import RowsNetwork

    side = image_size or checkpoint.image_size
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as work:  # an error leaves no file in `out`
        done = {}
        for precision in precisions:
            path = Path(work, file_name(stem, precision, batch))
            rows = RowsNetwork(network, checkpoint.size, side, half=precision == "fp16")
            with torch.no_grad():
                torch.onnx.export(
                    rows, (torch.zeros(batch, 3, side, side),), str(path), dynamo=False, opset_version=OPSET, input_names=[INPUT], output_names=[OUTPUT]
                )
            clean(path)
            done[precision] = path
        return {precision: path.replace(out / path.name) for precision, path in done.items()}
