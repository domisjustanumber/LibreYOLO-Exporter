"""Train small LibreYOLO26-n models on drawn figures, for `check_plugin.py` and `check_exporter.py`. Run it in the environment of export-env/:

    <python of export-env> tests/train_models.py <runs> pose 25
    <python of export-env> tests/train_models.py <runs> pose17 22
    <python of export-env> tests/train_models.py <runs> detect 15

A run takes about 6 minutes on 4 cores. `<runs>/data/<name>/images/val` then has 16 pictures, and `<runs>/<name>` is the training
folder. After the runs of `pose` and `detect`, run `make_models.py`.
"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 320, 240
COLORS = [(0, 255, 255), (255, 0, 0), (0, 255, 0), (255, 0, 255), (255, 255, 0)]
# The 17 points of `pose17`, in the order of COCO: (from, to, part of the way) between the 5 points of a figure.
BETWEEN = [
    (0, 0, 0), (0, 1, 0.1), (0, 2, 0.1), (0, 1, 0.2), (0, 2, 0.2), (0, 1, 0.5), (0, 2, 0.5), (0, 1, 0.75), (0, 2, 0.75),
    (1, 1, 0), (2, 2, 0), (1, 3, 0.5), (2, 4, 0.5), (1, 3, 0.75), (2, 4, 0.75), (3, 3, 0), (4, 4, 0),
]  # fmt: skip


def draw_figure(image, x, y, s) -> np.ndarray:
    """A figure with a head, two hands and two feet. Return these 5 points."""
    points = np.array([[x, y - s / 2], [x - s / 3, y], [x + s / 3, y], [x - s / 4, y + s / 2], [x + s / 4, y + s / 2]])
    for point in points:
        cv2.line(image, (int(x), int(y)), tuple(map(int, point)), (40, 40, 220), max(2, int(s / 12)))
    for point, color in zip(points, COLORS, strict=True):
        cv2.circle(image, tuple(map(int, point)), max(3, int(s / 9)), color, -1)
    return points


def draw_block(image, x, y, s) -> np.ndarray:
    points = np.array([[x - s / 3, y - s / 3], [x + s / 3, y + s / 3]])
    cv2.rectangle(image, tuple(map(int, points[0])), tuple(map(int, points[1])), (200, 120, 20), -1)
    return points


def label(name: str, kind: int, points: np.ndarray, margin: float) -> str | None:
    """The line of one object in the label file. A pose dataset has only figures."""
    if name != "detect" and kind:
        return None
    (x1, y1), (x2, y2) = points.min(0) - margin, points.max(0) + margin
    values = [kind, (x1 + x2) / 2 / WIDTH, (y1 + y2) / 2 / HEIGHT, (x2 - x1) / WIDTH, (y2 - y1) / HEIGHT]
    if name == "pose17":
        points = np.array([points[a] * (1 - part) + points[b] * part for a, b, part in BETWEEN])
    if name != "detect":
        values += [value for x, y in points for value in (x / WIDTH, y / HEIGHT, 2)]
    return " ".join(map(str, values))


def make_data(folder: Path, name: str) -> Path:
    rng = np.random.default_rng(0)
    for split, count in (("train", 160), ("val", 16)):
        images, labels = folder / "images" / split, folder / "labels" / split
        for path in (images, labels):
            path.mkdir(parents=True, exist_ok=True)
        for number in range(count):
            image = (rng.normal(0, 8, (HEIGHT, WIDTH, 3)) + rng.integers(60, 190, 3)).clip(0, 255).astype(np.uint8)
            lines = []
            for index in range(rng.integers(1, 3)):
                s, x, y = rng.uniform(70, 130), rng.uniform(60, WIDTH - 60), rng.uniform(70, HEIGHT - 70)
                kind = int(rng.integers(0, 2)) if index else 0
                points = (draw_block if kind else draw_figure)(image, x, y, s)
                lines.append(label(name, kind, points, s / 9))
            cv2.imwrite(str(images / f"{number:03}.png"), image)
            (labels / f"{number:03}.txt").write_text("".join(f"{line}\n" for line in lines if line), encoding="utf-8")
    text = f"path: {folder.as_posix()}\ntrain: images/train\nval: images/val\nnames: {{0: figure{', 1: block' if name == 'detect' else ''}}}\n"
    if name == "pose":
        text += "kpt_shape: [5, 3]\nflip_idx: [0, 2, 1, 4, 3]\n"
    if name == "pose17":
        text += "kpt_shape: [17, 3]\nflip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
    (folder / "data.yaml").write_text(text, encoding="utf-8")
    return folder / "data.yaml"


def main() -> None:
    from libreyolo.models.libreyolo26.model import LibreYOLO26

    runs, name, epochs = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    data = make_data(runs / "data" / name, name)
    if name == "detect":
        shutil.copy(data.parent / "images/val/000.png", runs / "picture.png")
    LibreYOLO26(size="n", task="detect" if name == "detect" else "pose").train(
        data=str(data), epochs=epochs, batch=8, imgsz=WIDTH, device="cpu", workers=0, pretrained=False, project=str(runs), name=name,
        exist_ok=True, eval_interval=5, no_aug_epochs=min(5, epochs - 1), lr0=1e-3, backbone_lr_mult=1.0, neck_lr_mult=1.0,
    )  # fmt: skip


if __name__ == "__main__":
    main()
