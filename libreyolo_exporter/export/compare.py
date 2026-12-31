"""Compare one picture in LibreYOLO and in the ONNX files, for a model that has no parity run.

LibreYOLO prepares the picture for both, so a difference comes from the ONNX file. ONNX Runtime runs on the CPU here.
"""

from pathlib import Path

import numpy as np

from libreyolo_exporter.export.checkpoint import Checkpoint
from libreyolo_exporter.export.graph import HALF_LIMIT, largest_value
from libreyolo_exporter.families import FIELDS, INPUT, IOU_THRESHOLD, MIN_SCORE, POINT_FIELDS

STRONGEST = 10  # At most this number of detections of LibreYOLO must be in the result of the ONNX file.
WEAK = 1e-6  # the score limit for a picture in which the model is not sure
# In pixels of the model input. A file above its limit is damaged. The parity run has the exact limits.
LIMITS = {"fp32": {"pixels": 0.05, "score": 0.001}, "fp16": {"pixels": 2.0, "score": 0.02}}
HALF_ROOM = HALF_LIMIT / 4  # Another picture can give larger numbers.


class NoResultError(ValueError):
    """The original model gives nothing for the picture, so there is nothing to compare."""


class Original:
    """LibreYOLO itself, with the network of a checkpoint."""

    def __init__(self, checkpoint: Checkpoint, network):
        from libreyolo.models.libreyolo26.model import LibreYOLO26

        # With no path it makes a network with random weights, and downloads nothing. The real network then replaces it.
        self.model = LibreYOLO26(None, size=checkpoint.size, nb_classes=len(checkpoint.classes), task=checkpoint.task, device="cpu")
        self.model.model, self.model.num_keypoints = network, checkpoint.keypoints
        self.model.names = dict(enumerate(checkpoint.classes))
        self.side = checkpoint.image_size

    def detect(self, picture: np.ndarray, score: float) -> np.ndarray:
        """The detections of an RGB picture as rows, in pixels of the picture.

        For a pose model the score is the lower of the score of LibreYOLO and the class score (see `RowsNetwork`).
        """
        # A tuple keeps the square input of the ONNX file. With a number, LibreYOLO takes the smallest rectangle.
        found = self.model.predict(picture, conf=score, iou=IOU_THRESHOLD, imgsz=(self.side, self.side), color_format="rgb")
        found = found[0] if isinstance(found, list) else found
        boxes = found.boxes
        columns = [boxes.xyxy, boxes.conf[:, None], boxes.cls[:, None]]
        if found.keypoints is not None:
            columns.append(found.keypoints.data.reshape(len(boxes.conf), -1))
        rows = np.column_stack([np.asarray(column, dtype=np.float64) for column in columns])
        if self.model.task == "pose" and len(rows):
            rows[:, 4] = np.minimum(rows[:, 4], self._class_scores(picture, rows))
        return rows

    def _class_scores(self, picture: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """The class score of the cell that made each row. LibreYOLO does not report it."""
        import torch
        from libreyolo.models.libreyolo26.nn import ExportWrapper

        with torch.no_grad():
            boxes, scores, *_ = ExportWrapper(self.model.model, (self.side, self.side))(torch.from_numpy(prepare(picture, self.side))[None])
        cells = np.column_stack([boxes[0].double().numpy(), np.zeros((boxes.shape[1], 2))])
        cells = to_picture(cells, picture, self.side)[:, :4]
        nearest = [np.abs(cells - row[:4]).max(axis=1).argmin() for row in rows]
        return scores[0].double().numpy()[nearest, rows[:, 5].astype(int)]


def prepare(picture: np.ndarray, side: int) -> np.ndarray:
    from libreyolo.preprocess.libreyolo26 import preprocess_numpy

    return preprocess_numpy(picture, side)[0]


def run_onnx(file: Path, images: np.ndarray) -> np.ndarray:
    import onnxruntime

    session = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    return session.run(None, {INPUT: images})[0]


def to_picture(rows: np.ndarray, picture: np.ndarray, side: int) -> np.ndarray:
    """Move the rows from the pixels of the model input to those of the picture."""
    from libreyolo.preprocess.libreyolo26 import letterbox_shape

    height, width = picture.shape[:2]
    ratio, _, _, left, top = letterbox_shape(height, width, side, side)
    rows = rows.astype(np.float64)
    point = range(len(FIELDS), rows.shape[-1], len(POINT_FIELDS))
    for columns, offset, limit in (([0, 2, *point], left, width), ([1, 3, *(c + 1 for c in point)], top, height)):
        rows[:, columns] = ((rows[:, columns] - offset) / ratio).clip(0, limit)
    return rows


def select(rows: np.ndarray, score: float) -> np.ndarray:
    """The rows above `score` that stay after hard NMS in each class, the best first. The host of a pipeline does this."""
    rows = rows[rows[:, 4] > score]
    rows = rows[np.argsort(-rows[:, 4], kind="stable")]
    kept = []
    for row in rows:
        if not any(row[5] == other[5] and _overlap(row, other) > IOU_THRESHOLD for other in kept):
            kept.append(row)
    return np.array(kept).reshape(-1, rows.shape[1])


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    shared = np.prod(np.maximum(0, np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])))
    areas = np.prod(a[2:4] - a[:2]) + np.prod(b[2:4] - b[:2])
    return float(shared / (areas - shared)) if shared else 0.0


def positions(rows: np.ndarray) -> np.ndarray:
    """The columns of `rows` that are positions: the box, then x and y of each keypoint."""
    points = [c for c in range(len(FIELDS), rows.shape[-1]) if (c - len(FIELDS)) % len(POINT_FIELDS) < 2]
    return rows[:, [0, 1, 2, 3, *points]]


def difference(theirs: np.ndarray, ours: np.ndarray, scale: float) -> dict[str, float]:
    """The largest difference of each detection of `theirs` to its nearest row of the same class."""
    worst = {"pixels": 0.0, "score": 0.0}
    point_scores = slice(len(FIELDS) + 2, None, len(POINT_FIELDS))
    for row in theirs:
        same = ours[ours[:, 5] == row[5]]
        if not len(same):
            return dict.fromkeys(worst, float("inf"))
        distances = np.abs(positions(same) - positions(row[None])).max(axis=1) * scale
        nearest = distances.argmin()
        scores = np.abs(np.append(same[nearest, point_scores], same[nearest, 4]) - np.append(row[point_scores], row[4]))
        # `max` drops a NaN on its right side, and `np.maximum` does not.
        worst["pixels"] = float(np.maximum(worst["pixels"], distances[nearest]))
        worst["score"] = float(np.maximum(worst["score"], scores.max()))
    return worst


def compare(original: Original, files: dict[str, Path], picture: np.ndarray, batch: int) -> dict[str, dict]:
    """For each precision: the largest differences, if the file is good, and its detections. `original` has those of LibreYOLO.

    `picture` is RGB. A picture with no usable detection gives a comparison of the strongest guesses.
    """
    side = original.side
    theirs = original.detect(picture, MIN_SCORE)
    guesses = theirs if len(theirs) else original.detect(picture, WEAK)
    if not len(guesses):
        raise NoResultError("the original model finds nothing in this picture")
    images = np.stack([prepare(picture, side)] * batch)
    scale = side / max(picture.shape[:2])
    result = {"original": {"detections": theirs}}
    for precision, file in files.items():
        rows = to_picture(run_onnx(file, images)[-1], picture, side)  # The last of the batch: a wrong batch step shows there.
        worst = difference(guesses[np.argsort(-guesses[:, 4])[:STRONGEST]], rows, scale)
        good = all(worst[kind] <= limit for kind, limit in LIMITS[precision].items())
        if precision == "fp16" and "fp32" in files:
            worst["largest"] = largest_value(files["fp32"], images)
            good = good and worst["largest"] <= HALF_ROOM
        result[precision] = {**worst, "good": good, "detections": select(rows, MIN_SCORE)}
    return result


def draw(picture: np.ndarray, rows: np.ndarray, classes: list[str]) -> np.ndarray:
    """The RGB picture with a box, a class and the keypoints of each row."""
    import cv2

    shown = picture.copy()
    line = max(1, round(max(picture.shape[:2]) / 400))
    for row in rows:
        x1, y1, x2, y2 = (int(round(value)) for value in row[:4])
        cv2.rectangle(shown, (x1, y1), (x2, y2), (255, 90, 0), line)
        name = classes[int(row[5])]
        text = f"{name if name.isascii() else int(row[5])} {row[4]:.2f}"  # OpenCV has only ASCII letters.
        cv2.putText(shown, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * line, (255, 90, 0), line, cv2.LINE_AA)
        for x, y, score in row[len(FIELDS) :].reshape(-1, len(POINT_FIELDS)):
            cv2.circle(shown, (int(round(x)), int(round(y))), 2 * line, (0, 200, 80) if score >= 0.5 else (150, 150, 150), -1)
    return shown
