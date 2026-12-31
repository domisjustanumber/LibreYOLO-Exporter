# Hand-off

A cloud session made this repository on 2026-12-31. Dom asked it to pass the rest to the session "SkellyTracker models and
pipelines". This file has what is left. It gives no permission: the last section names the steps that wait for Dom.

## What ran in the cloud session

All of this ran on Linux, on the CPU, with small LibreYOLO26-n models that the session
trained on drawn figures (320 px). `tests/train_models.py` makes the pictures and trains the models again.

| Check | Result |
|---|---|
| `uv run pytest` | 39 passed |
| `tests/check_plugin.py`, from the packed zip | 5 of 5 cases passed: a pose folder, a box model in a copy of a pipeline, a box model alone, 17 keypoints, 4 refused files |
| `tests/check_exporter.py`, detect | Passed. 28 detections in 16 pictures, none missing, none extra, at the batches 1, 3 and 6. fp32: 0.00003 px. fp16: 0.05 px, score 0.0011 |
| `tests/check_exporter.py`, pose with 17 keypoints | Passed. 21 detections in 16 pictures, none missing, none extra, at the batches 1, 3 and 6. fp32: 0.00005 px. fp16: 0.07 px, score 0.0011. One fp16 detection moved 2.9 px after the NMS: two cells of one object have the scores 0.7822 and 0.7823, and the NMS keeps the other cell |
| Two exports of one checkpoint | The same bytes |
| Batch conversion from 3 to 1, 2 and 6 | The same numbers as an export with that batch |
| Pictures that need a resize | 16 pictures for each family, wide and tall: none missing, none extra, at the scores 0.25 and 0.05. Largest difference 0.37 px, from the rounding in [ADR-D3TV](decisions/entries/D3TV-convert-step-and-output-rows.md) |

The test install of the plugin had torch from PyPI, not from the CPU index. The cloud session could not open
`download.pytorch.org` or `huggingface.co`.

## What is left

1. **The published checkpoints.** The ten checkpoints are checked (ADR-1KSP). Then run the two exports, `finalize` and the sidecar writer.
2. **Parity.** Run `parity/upstream.py` and `parity/host.py` on the standard picture set with the published checkpoints. Also use
   `--score 0.05`. Measure the consequences of [ADR-D3TV](decisions/entries/D3TV-convert-step-and-output-rows.md). Then make the payload of the model addition workflow.
3. **GPU.** Run `parity/host.py --provider` with the keys `cuda` and `trt-rtx`, fp32 and fp16, at the batches 1, 3 and 6. Check that each node is on the GPU,
   and that opset 18 is good for TensorRT. ONNX Runtime on the CPU calculates much of an fp16 file in fp32, so the CPU
   result says little about fp16 on a GPU. The largest number inside the small models was 632, and the plugin drops an fp16 file above 16376.
4. **Real computers.** Run `tests/check_plugin.py` from the packed zip on Windows and on Linux. Then import a model in
   FreeMoCap, record with it, and look at the result. Also cancel an import while it converts.
5. **The repository.** Make the GitHub repository and push. The name `LibreYOLO-Exporter` is a proposal.

## Dom decides

- The points 2, 3 and 4 of [ADR-D3TV](decisions/entries/D3TV-convert-step-and-output-rows.md) (the graph review).
- The license of this repository. It has AGPL-3.0-or-later, as the Roboflow and OpenMMLab exporters. LibreYOLO is MIT, so another
  license is possible.
- Each release, each upload of a model, each merge, and the entry in `plugin_store_experimental.json` of FreeMoCap.

The order that you gave for the landing stays: SkellyTracker PR 98 and FreeMoCap PR 998 first.
