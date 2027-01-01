# 36K1 — The fp16 method and the limits of the comparison

**Status:** accepted, 2026-12-31 (agent; the user did not decide it).

## Decision

1. `ExportWrapper.half()` of LibreYOLO makes the network of an fp16 file. The boxes, the scores and the layer that
   calculates the keypoints stay in float32. The input and the output are also float32
   ([ADR-D3TV](D3TV-convert-step-and-output-rows.md), point 5).
2. [`export/compare.py`](../../libreyolo_exporter/export/compare.py) compares each file with LibreYOLO on one picture. It
   uses the 10 strongest detections of LibreYOLO, before the NMS of the host. When LibreYOLO finds nothing with a score
   above 0.25, it uses the 10 strongest guesses. A file is good when each difference is at or below its limit:

   | Precision | Position, in pixels of the model input | Score |
   |---|---|---|
   | fp32 | 0.05 | 0.001 |
   | fp16 | 2.0 | 0.02 |

3. An fp16 file is good only when the largest number in the fp32 network is also at or below 16376. This is a quarter of
   65504, the largest number of fp16.

## Reason

- LibreYOLO keeps the keypoint layer in float32 because fp16 cannot hold the positions of keypoints
  ([`nn.py:639-644`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L639-L644)).
- The limits find a damaged file. The largest differences of a good file are far below them.
- ONNX Runtime calculates much of an fp16 file in float32 on the CPU. So the comparison on the CPU does not find a number
  that is too large for fp16, and point 3 is necessary. Another picture can give larger numbers, so point 3 leaves room.

## Evidence

- `tests/check_exporter.py` on Linux, on the CPU, 2026-12-31. The models were two LibreYOLO26 `n` models of 320 pixels,
  trained on drawn figures with `tests/train_models.py`. The run had 16 pictures and the batches 1, 3 and 6. No detection
  was missing, and none was extra. The run was before `compare.py` took the results of LibreYOLO from `ExportWrapper`. The
  largest differences were:

  | Model | Detections | fp32, pixels | fp16, pixels | fp16, score |
  |---|---|---|---|---|
  | Detect | 28 | 0.00003 | 0.05 | 0.0011 |
  | Pose, 17 keypoints | 21 | 0.00005 | 0.07 | 0.0011 |

- After the NMS, one fp16 pose detection moved 2.9 pixels. Two cells of one object had the scores 0.7822 and 0.7823, and the
  NMS kept the other cell. The comparison of point 2 is before the NMS, so such a change does not fail a file.
- The ten published models, 2026-12-31, Windows, RTX 3070, 19 pictures, batch 3. All 50 checks of `parity/gpu.py` passed: fp32 on
  `cuda`, `trt-rtx` and `directml`, and fp16 on `cuda` and `trt-rtx`, each against the fp32 file on the CPU. Each node was on the
  GPU. The worst values of fp16 were a mean score difference of 0.0056, 4 detections of 140 on one side only, and 31 keypoints of
  1326 too far away. The largest number in a network was 13180 (pose `xl`).
- The same models in skellytracker on the CPU against LibreYOLO, at the scores 0.25 and 0.05: no fp32 file had a missing or an
  extra detection, and the positions differ by less than 0.5 pixels, which is the rounding of the resize (ADR-D3TV).
- The largest number in the small models was 632. In the published `n` pose model at 640 pixels it was 1271, in the
  keypoint layer.

## Consequences

- The values above are from small trained models on the CPU. [`parity/gpu.py`](../../libreyolo_exporter/parity/gpu.py) checks the
  published models on a GPU, with the limits of skellyspecs.
