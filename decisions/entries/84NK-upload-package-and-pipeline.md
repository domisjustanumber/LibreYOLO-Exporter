# 84NK — The upload package and the pipeline

**Status:** proposed, 2027-01-01 (exporter). It waits for the word of the user on the upload and on the two differences in item 4.

## Decision

1. **Pipeline.** `exports/pipelines/libreyolo26-rtmw-wholebody.pipeline.yaml` is the built-in `yolox-rtmw-wholebody` with LibreYOLO26
   `m` as its person detector. [`pipeline.py`](../../libreyolo_exporter/sidecar/pipeline.py) writes it. Never write it by hand. Run
   it again after each change of the sidecar: the file names the sidecar by its SHA-256.
2. **Package.** [`package.py`](../../libreyolo_exporter/export/package.py) makes the folder for the Hugging Face repository
   `domscott/freemocap-experimental`. It holds the published files, the sidecars, the licenses, the pipeline and the model card of the
   repository with a section for LibreYOLO26. It uploads nothing.
3. **Upload.** The sidecars and the pipeline have a pre-release `schema_version`, and skellyspecs does not permit the publication of
   such a file. The yes of the user to the upload is an exception to that rule, for that upload only.
4. **Differences for the user to accept.** The intakes have two differences from LibreYOLO with no decision of the user:
   - LibreYOLO divides both axes by one scale, and skellytracker divides each axis by its own scale.
   - LibreYOLO drops a box with no area before its NMS, and skellytracker does it after the NMS.

   Until the user accepts them, or the spec changes, the verdict of the two intakes is `does not describe`.

## Reason

- Item 1: a pipeline with only one different node shows only the effect of the detector.
- Item 2: the repository also holds models of other exporters, so the package must not replace its model card.

## Evidence

- The intakes in `payloads/` have the measured size of the first difference, and the script that measured it.
- COCO val2017, 5000 pictures, size `n`, NMS IoU 0.7 and score 0.001, 2027-01-01. The first column is LibreYOLO as it is. The second
  is LibreYOLO with the row form of ADR-D3TV: one class for each cell, and the class score for a pose.

  | AP | LibreYOLO | LibreYOLO in the row form | The ONNX file in skellytracker | Published |
  |---|---|---|---|---|
  | Box | 41.8 | 41.2 | 41.2 | 41.8 |
  | Keypoint | 57.0 | 54.9 | 54.8 | 56.9 |

  The ONNX file agrees with LibreYOLO. The row form costs 0.6 points of box AP and 2.1 points of keypoint AP.
  With the limits of the sidecar, the values are 40.2 and 54.5.
- The pipeline ran on 300 frames of one video with one person, on `cpu`, `cuda` and `trt-rtx`. The median distance to the keypoints of
  the same pipeline with YOLO26 `m` was 0.6 to 1.1 pixels of a 720 x 1280 picture.
