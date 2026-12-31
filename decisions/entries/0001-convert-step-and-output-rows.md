# 0001 — The convert step, the output rows and the score of a pose model

**Status:** proposed, 2026-12-31. The user decides points 2, 3 and 4 in the graph review.

## Decision

1. The plugin and the exporter use one convert step. It reads the checkpoint with `weights_only=True`, makes a new network of
   LibreYOLO and loads the tensors with `strict=True`. Nothing of the file runs.
2. The ONNX file has one output with a row for each candidate: box, score, class, and x, y and score of each keypoint. The host
   does the NMS. LibreYOLO exports three or four outputs, and the sidecar format has no form for these with keypoints.
3. The score of a pose row is the lower of the class score and the joined score.
4. A row has only the best class of its cell.
5. An fp16 file takes and gives float32. The cast is in the file.
6. The plugin always asks for the keypoint names.

## Reason

- Point 3: LibreYOLO reports a joined score, `class ** (1 - w) * quality ** w`. But it keeps a detection only when both the class
  score and the joined score are above the limit (`postprocess/libreyolo26.py`). With the joined score alone, a host gave 4 to
  17 detections in pictures where LibreYOLO gives 1 to 3. The lower of the two is above a limit only when both are.
- Point 6: a checkpoint of LibreYOLO 1.10.0 holds the number of the keypoints, not their names.

## Consequences

- The score that FreeMoCap shows for a pose detection can be lower than the score that LibreYOLO reports.
- LibreYOLO orders its NMS by the class score. The host orders it by the score of the row. The result can be different for
  two boxes that overlap when the joined score of the better one is lower than its class score.
- LibreYOLO can report two classes for one cell. The ONNX file reports one.
- LibreYOLO drops a box that is fully in the padding before its NMS. The host does that after the NMS.
- LibreYOLO moves a box back to the picture with one scale for both sides. skellytracker uses the rounded size of each side,
  which is the exact inverse of the resize. When the resize rounds, the two differ by less than half a pixel of the input.

## Open work

- Measure these consequences on COCO with the published checkpoints.
