# D3TV — The convert step, the output rows and the score of a pose model

**Status:** accepted, 2026-12-31 (user). The user decided points 2, 3 and 4 in the graph review.

## Decision

1. The plugin and the exporter use one convert step. It reads the checkpoint with `weights_only=True`, makes a new network of
   LibreYOLO and loads the tensors with `strict=True`. Nothing of the file runs.
2. The ONNX file has one output with a row for each candidate: box, score, class, and x, y and score of each keypoint. The host
   does the NMS. LibreYOLO exports three or four outputs, and the sidecar format has no form for these with keypoints.
3. The score of a pose row is the class score, as in the files of Ultralytics YOLO26. Each keypoint has its own score. The file
   does not give the quality, which is one number for the whole pose.
4. A row has only the best class of its cell.
5. An fp16 file takes and gives float32. The cast is in the file.
6. The plugin always asks for the keypoint names.

## Reason

- Point 3: LibreYOLO reports a joined score, `class ** (1 - w) * quality ** w`. But it keeps a detection only when both the class
  score and the joined score are above the limit (`postprocess/libreyolo26.py`), and it orders its NMS by the class score. A host
  has one score for both. The class score gives the nearest result:

  | Score of the row, size `n`, 60 pictures of COCO val2017 | Missing and extra at 0.25, of 145 | At 0.05, of 250 |
  |---|---|---|
  | Class score | 0 and 0 | 0 and 0 |
  | The lower of the class score and the joined score | 1 and 1 | 2 and 1 |
  | Joined score | 13 and 139 | 26 and 3675 |

- Point 4: on 200 pictures, 0.9 % (`n`) and 1.2 % (`m`) of the detections of LibreYOLO are missing at the limit 0.25, and about 6 %
  at 0.05. On 100 of these pictures each of the 173 missing detections was a second class of an object that the file also gives.
- Point 6: a checkpoint of LibreYOLO 1.10.0 holds the number of the keypoints, not their names.

## Consequences

- The score that FreeMoCap shows for a pose detection can be lower than the score that LibreYOLO reports.
  The mean difference is 0.05 to 0.07 at the limit 0.25.
- A person with a class score above the limit and a joined score below it stays. LibreYOLO drops it. This was 1 of 157 detections
  for `s` and 1 of 152 for `m` at the limit 0.25.
- LibreYOLO can report two classes for one cell. The ONNX file reports one.
- LibreYOLO drops a box that is fully in the padding before its NMS. The host does that after the NMS.
- LibreYOLO moves a box back to the picture with one scale for both sides. skellytracker uses the rounded size of each side,
  which is the exact inverse of the resize. When the resize rounds, the two differ by less than half a pixel of the input.

## The gate of skellyspecs

Measured on 2027-01-01 with [`gate.py`](../../libreyolo_exporter/parity/gate.py), on 19 pictures, against LibreYOLO as it is. Each of the
20 files passes, with the rules of skellyspecs 667fd93:

- **Point 3.** The mean difference between the class score and the joined score of a person is 0.10 to 0.12, and the largest is 0.36. The
  value above is from other pictures. skellyspecs ADR-110M compares the class score of the file with the class score of LibreYOLO. LibreYOLO
  keeps its candidates and orders its NMS by that score. No detection is missing or extra, and no keypoint moves.
- **Point 4.** The box models `s`, `l` and `xl` have one detection fewer than LibreYOLO, and it is always a second class of an object.
  In `xl`, the NMS also keeps another cell for one spoon, and its score is 0.026 lower. skellyspecs ADR-DAB4 permits another number of rows.
- Two other forms of the score of a pose do not agree with LibreYOLO on 100 pictures of COCO, for the sizes `n`, `s` and `m`. The
  joined score gives about two times the detections. The joined score, with 0 for a class score below the limit, gives the same detections,
  but the NMS then keeps another row for some persons, and more than 10 % of the keypoints move.
