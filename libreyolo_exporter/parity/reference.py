"""LibreYOLO on the pictures of the parity run, for the reference files of skellyspecs (`parity.md`). Run it in export-env/,
between the two steps of `gate`, which gives all commands:

    uv run --project export-env --no-sync python -m libreyolo_exporter.parity.reference \\
        --family libreyolo26_pose --checkpoints <folder> --work temp/gate --sizes n

For each picture it writes rows in the columns of the ONNX file, in pixels of the picture:

- `final`: LibreYOLO as it is, in float32, with the defaults of its `predict`.
- `same_score`: the rows of `final`, with the class score of LibreYOLO in place of the joined score that it reports for a pose
  (skellyspecs ADR-110M). LibreYOLO keeps its candidates and orders its NMS by the class score.
- `one_class`: LibreYOLO as it is, but a cell has only its best class. It shows which detections that step alone adds or removes.
- `accepted`: the same raw outputs, with the value of the sidecar for each difference that the user accepted, all in one calculation:
  the score of a row is the class score (ADR-D3TV item 3), a cell has only its best class (ADR-D3TV item 4), each axis has its own
  scale, and a box in the padding goes after the NMS (ADR-63WC items 1 and 2). Each other step is the code of LibreYOLO.
- `fp32`, `fp16`: the rows of each ONNX file, through the same calculation as `accepted`.

`<name>_low` has a lower score limit: it gives the other value of a row that only one side keeps. No code of skellytracker runs here.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from libreyolo_exporter.export.checkpoint import build_network, read_checkpoint
from libreyolo_exporter.export.compare import Original, prepare
from libreyolo_exporter.export.convert import go_offline
from libreyolo_exporter.families import FIELDS, IOU_THRESHOLD, MIN_SCORE, POINT_FIELDS, PRECISIONS, SIZES, load_family

LOW = 0.05


def table(found: dict) -> np.ndarray:
    """A result of LibreYOLO as rows."""
    columns = [found["boxes"], found["scores"][:, None], found["classes"][:, None]]
    if "keypoints" in found:
        columns.append(found["keypoints"].flatten(1))
    return np.column_stack([np.asarray(column, dtype=np.float32) for column in columns])


def unchanged(raw: list, task: str, size: str, side: int, shape: tuple[int, int], score: float = MIN_SCORE) -> np.ndarray:
    from libreyolo.postprocess.libreyolo26 import postprocess

    height, width = shape
    return table(postprocess(raw, task=task, size=size, conf_thres=score, iou_thres=IOU_THRESHOLD, input_size=side, original_size=(width, height)))


def best_class(scores):
    """The scores with only the best class of each cell."""
    import torch

    best, index = scores.max(-1, keepdim=True)
    return torch.zeros_like(scores).scatter(2, index, best)


def same_score(final: np.ndarray, raw: list, task: str, size: str, side: int, shape: tuple[int, int]) -> np.ndarray:
    """`final` with the class score that LibreYOLO has for each row. The weight 0 for the quality leaves the class score as it is."""
    from libreyolo.postprocess.libreyolo26 import QUALITY_WEIGHT

    if task != "pose":
        return final
    with patch.dict(QUALITY_WEIGHT["pose"], {size: 0.0}):
        every = unchanged(raw, task, size, side, shape)
    found = final.copy()
    for row in found:
        same = (np.delete(every, 4, axis=1) == np.delete(row, 4)).all(axis=1)
        if same.sum() != 1:
            raise SystemExit(f"{same.sum()} rows of LibreYOLO have the values of the row {row[:6]}")
        row[4] = every[same][0, 4]
    return found


def with_accepted_steps(raw: list, task: str, size: str, side: int, shape: tuple[int, int], score: float = MIN_SCORE) -> np.ndarray:
    from libreyolo.postprocess import libreyolo26 as post
    from libreyolo.preprocess.libreyolo26 import letterbox_shape

    boxes, scores, *pose = raw
    scores = best_class(scores)
    height, width = shape
    _, new_h, new_w, left, top = letterbox_shape(height, width, side, side)
    # LibreYOLO takes the padding off, with the scale 1 and the limits of the resized picture. It drops no box here: `_clip` comes later.
    with (
        patch.object(post, "_undo", lambda *_: (1.0, left, top, (new_w, new_h))),
        patch.object(post, "_clip", lambda found, _: found),
        patch.dict(post.QUALITY_WEIGHT["pose"], {size: 0.0}),
    ):
        found = post.postprocess([boxes, scores, *pose], task=task, size=size, conf_thres=score, iou_thres=IOU_THRESHOLD, input_size=side)
    found.pop("num_detections")
    found["boxes"] = post._clip(found["boxes"], (new_w, new_h))
    inside = (found["boxes"][:, 2:] > found["boxes"][:, :2]).all(dim=1)
    rows = table({name: value[inside] for name, value in found.items()}).astype(np.float64)
    for axis, factor in enumerate((width / new_w, height / new_h)):
        rows[:, [axis, axis + 2, *range(len(FIELDS) + axis, rows.shape[1], len(POINT_FIELDS))]] *= factor
    return rows.astype(np.float32)


def as_raw(rows: np.ndarray, classes: int, task: str) -> list:
    """The rows of an ONNX file as the raw outputs of LibreYOLO. The quality is not in the file, and it has no weight."""
    import torch

    data = torch.from_numpy(rows)[None]
    scores = torch.zeros(1, len(rows), classes).scatter(2, data[..., 5:6].long(), data[..., 4:5])
    points = [data[..., len(FIELDS) :].reshape(1, len(rows), -1, len(POINT_FIELDS)), data[..., 4:5]] if task == "pose" else []
    return [data[..., :4], scores, *points]


def run(family, size: str, checkpoints: Path, work: Path, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    checkpoint = read_checkpoint(checkpoints / family.CHECKPOINTS[size][0])
    original = Original(checkpoint, build_network(checkpoint))
    task, side = checkpoint.task, original.side
    pictures, files = np.load(work / "pictures.npz"), np.load(work / f"{family.MODEL_ID}-{size}.files.npz")
    found = {}
    for key in pictures.files:
        picture = pictures[key]
        shape = picture.shape[:2]
        tensor = prepare(picture[..., ::-1].copy(), side)
        if not np.array_equal(tensor, files[f"{key}/tensor"]):
            raise SystemExit(f"{key}: the input tensor of skellytracker is not that of LibreYOLO")
        with torch.no_grad():
            raw = list(original.network(torch.from_numpy(tensor)[None]))
        found[f"{key}/final"] = unchanged(raw, task, size, side, shape)
        found[f"{key}/same_score"] = same_score(found[f"{key}/final"], raw, task, size, side, shape)
        found[f"{key}/one_class"] = unchanged([raw[0], best_class(raw[1]), *raw[2:]], task, size, side, shape)
        sources = {"accepted": raw} | {p: as_raw(files[f"{key}/{p}_rows"], len(checkpoint.classes), task) for p in PRECISIONS}
        for name, source in sources.items():
            found[f"{key}/{name}"] = with_accepted_steps(source, task, size, side, shape)
            found[f"{key}/{name}_low"] = with_accepted_steps(source, task, size, side, shape, LOW)
    np.savez(work / f"{family.MODEL_ID}-{size}.upstream.npz", threads=threads, **found)
    print(family.MODEL_ID, size, {name: sum(len(found[f"{key}/{name}"]) for key in pictures.files) for name in ("final", "accepted", *PRECISIONS)}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    go_offline()
    for size in args.sizes:
        run(args.family, size, args.checkpoints, args.work, args.threads)


if __name__ == "__main__":
    main()
