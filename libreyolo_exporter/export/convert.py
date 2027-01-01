"""Convert one checkpoint of LibreYOLO26 to ONNX files: a published checkpoint, or one that a user trained."""

import os
import tempfile
from pathlib import Path

from libreyolo_exporter.export.checkpoint import Checkpoint
from libreyolo_exporter.families import BATCH, INPUT, OPSET, OUTPUT, PRECISIONS, file_name


def go_offline() -> None:
    """Call it before the first import of libreyolo. The step needs no file of the web, so a library must not get one."""
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def convert(checkpoint: Checkpoint, network, out: Path, stem: str, *, batch: int = BATCH) -> dict[str, Path]:
    """Write one ONNX file for each precision. `network` comes from `build_network`, and does not change.

    The input and the output are float32 in each file.
    """
    import torch

    from libreyolo_exporter.export.graph import clean
    from libreyolo_exporter.export.network import RowsNetwork

    side = checkpoint.image_size
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as work:  # an error leaves no file in `out`
        done = {}
        for precision in PRECISIONS:
            path = Path(work, file_name(stem, precision, batch))
            rows = RowsNetwork(network, side, half=precision == "fp16")
            images = torch.zeros(batch, 3, side, side)
            with torch.no_grad():
                shape = (batch, *rows(images[:1]).shape[1:])  # one picture: fp16 is slow on the CPU
                torch.onnx.export(
                    rows, (images,), str(path), dynamo=False, opset_version=OPSET, input_names=[INPUT], output_names=[OUTPUT]
                )
            clean(path, shape)
            done[precision] = path
        return {precision: path.replace(out / path.name) for precision, path in done.items()}
