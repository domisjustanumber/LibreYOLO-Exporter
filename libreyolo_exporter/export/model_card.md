## LibreYOLO26

Object detectors for the 80 COCO classes, in `detectors/object_detectors/libreyolo26/`. Pose models with 17 keypoints for each person, in `detectors/keypoint_detectors/libreyolo26/coco17/`. Each input is 640 x 640.

| Size | Boxes, fp32 | Boxes, fp16 | Pose, fp32 | Pose, fp16 |
|---|---|---|---|---|
| n | 14 MB | 7 MB | 18 MB | 10 MB |
| s | 37 MB | 19 MB | 47 MB | 25 MB |
| m | 50 MB | 25 MB | 67 MB | 35 MB |
| l | 126 MB | 63 MB | 145 MB | 74 MB |
| xl | 221 MB | 111 MB | 240 MB | 122 MB |

### The LibreYOLO26 files are modified

These are not the original files of LibreYOLO, and LibreYOLO did not make or check them. [LibreYOLO-Exporter](https://github.com/domisjustanumber/LibreYOLO-Exporter) made them from the checkpoints of LibreYOLO (library [`libreyolo` 1.10.0](https://github.com/LibreYOLO/libreyolo/tree/a25f88c84310e003c2478aee2ce642e952b5ed2c)). There was no new training. The changes are:

- The PyTorch checkpoints were converted to ONNX (opset 20), with batch size 3.
- The outputs are joined in one output, with one row for each candidate. A row has only its best class.
- The score of a person in a pose model is the class score. LibreYOLO joins it with the expected quality of the pose.
- A maximum of four values replaces one pooling step, because TensorRT gave wrong numbers for it. The result is the same.
- The fp16 files have float16 weights. The inputs, the outputs, the boxes and the scores stay float32.

### Accuracy of LibreYOLO26

COCO val2017, 5000 pictures, fp32 files in skellytracker. The limits are those of the sidecars (NMS IoU 0.45, score 0.01). The published scores use the IoU 0.7 and the score 0.001.

| Size | Box AP | Published | Keypoint AP | Published |
|---|---|---|---|---|
| n | 40.2 | 41.8 | 54.5 | 56.9 |
| s | 48.7 | 50.7 | 64.2 | 66.3 |
| m | 50.3 | 52.4 | 66.8 | 69.0 |
| l | 53.7 | 56.0 | 68.7 | 71.1 |
| xl | 55.5 | 57.7 | 69.9 | 72.4 |

The limits, the one class for each row and the class score of a pose make the difference. With the limits of LibreYOLO and without the two changes, size n gives the published values.

## Pipeline `libreyolo26-rtmw-wholebody`

It finds one person with LibreYOLO26 m, then finds 133 whole-body keypoints with RTMW. The RTMW model is not in this repository. No test used a scene with more than one person.

It needs a version of skellytracker that reads sidecars of the version 2.0.0-alpha.2.

## Licence of LibreYOLO26

- **LibreYOLO26 ONNX files:** Apache-2.0. Each folder has the full text in `LICENSE` and the notices in `NOTICE`.
- **YAML files:** AGPL-3.0-or-later, the licence of [LibreYOLO-Exporter](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/main/LICENSE).
- **Training data:** the sidecars name the datasets. One of them, Objects365, is [available only for academic use](https://www.objects365.org/download.html).
