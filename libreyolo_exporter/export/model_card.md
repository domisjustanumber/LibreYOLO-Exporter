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

### Differences from LibreYOLO

The FreeMoCap team accepted these differences. The sizes come from 19 pictures: 13 of COCO val2017, and 6 made from them.

| Difference | Models | Size |
|---|---|---|
| A position uses the rounded size of each side of the resized picture. LibreYOLO uses one scale for the two sides. | all | at most 0.50 pixels of the 640-pixel input |
| A box that is fully in the padding goes after the NMS. LibreYOLO drops it before. | all | no change in the 19 pictures. A false box in the padding can push out a real box that it overlaps. |
| A candidate has only its best class. LibreYOLO can give one object two classes. | boxes | sizes s, l and xl: 1 detection fewer, of 142, 160 and 167. It is always a second class of an object. In xl, one score is also 0.026 lower. Sizes n and m: no change. |
| The score of a person is the **class score**: how sure the model is that it sees a person. LibreYOLO reports a **joined score**: the class score joined with the expected quality of the pose. | pose | the two scores differ by 0.10 to 0.12 on average, and by 0.36 at most. No person is missing or extra, and no keypoint moves. |

The comparison with the original uses the class score of LibreYOLO, which LibreYOLO itself uses to keep and to order its detections. Each file passes it.

The conversion adds less than 0.004 pixels and 0.00002 in a score to an fp32 file. For the fp16 files, each cell has the value that 95 % of the results do not exceed (COCO pictures), then the largest value of a pair (all 19 pictures):

| Model | Box, pixels | Box score | Keypoint, pixels | Keypoint score |
|---|---|---|---|---|
| Boxes n | 0.92 / 2.36 | 0.0090 / 0.0145 | - | - |
| Boxes s | 0.14 / 1.07 | 0.0037 / 0.0151 | - | - |
| Boxes m | 0.20 / 1.33 | 0.0098 / 0.0426 | - | - |
| Boxes l | 0.11 / 0.36 | 0.0030 / 0.0083 | - | - |
| Boxes xl | 0.11 / 1.45 | 0.0039 / 0.0092 | - | - |
| Pose n | 0.50 / 1.21 | 0.0028 / 0.0040 | 0.24 / 3.25 | 0.0024 / 0.0125 |
| Pose s | 0.13 / 0.24 | 0.0020 / 0.0023 | 0.10 / 0.89 | 0.0015 / 0.0041 |
| Pose m | 0.08 / 0.79 | 0.0009 / 0.0013 | 0.06 / 1.02 | 0.0010 / 0.0837 |
| Pose l | 0.14 / 0.29 | 0.0011 / 0.0016 | 0.07 / 2.44 | 0.0012 / 0.0040 |
| Pose xl | 0.19 / 0.24 | 0.0011 / 0.0012 | 0.06 / 0.63 | 0.0014 / 0.0055 |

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
