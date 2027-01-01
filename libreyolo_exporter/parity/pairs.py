"""Compare the detections of two sides, as `parity.md` and `validation-and-publishing.md` of skellyspecs say. It uses no code of
skellytracker, because it checks skellytracker. A side is the rows of one picture, in the columns of the ONNX file."""

import math

import numpy as np

from libreyolo_exporter.families import FIELDS, POINT_FIELDS

KINDS = ("box", "keypoint", "score", "keypoint_score")


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The IoU of each row of `a` with each row of `b`, and 0 for two classes."""
    sides = np.minimum(a[:, None, 2:4], b[None, :, 2:4]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = sides.clip(0).prod(axis=2)
    union = (a[:, 2:4] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:4] - b[:, :2]).prod(axis=1)[None] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0) * (a[:, None, 5] == b[None, :, 5])


def pairs(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int, float]]:
    """One to one, the largest IoU first, above 0."""
    table, found = overlaps(a, b), []
    while table.size and table.max() > 0:
        i, j = np.unravel_index(table.argmax(), table.shape)
        found.append((int(i), int(j), float(table[i, j])))
        table[i], table[:, j] = 0, 0
    return found


def compare(reference: np.ndarray, rows: np.ndarray, scale: tuple[float, float]) -> dict:
    """The values of one picture. `scale` changes its pixels to pixels of the model input, for x and y.

    Each kind has one value for each pair or keypoint, and an infinite value for a detection or a keypoint of one side only.
    `alone` has the rows of one side. `moved` and `moved_points` count the positions of the clear difference.
    """
    a, b, scale = reference.astype(np.float64), rows.astype(np.float64), np.asarray(scale)
    found = {kind: [] for kind in KINDS} | {"moved": 0, "moved_points": 0}
    together = pairs(a, b)
    for i, j, overlap in together:
        box = np.abs(a[i, :4] - b[j, :4]) * np.tile(scale, 2)
        found["box"].append(box.max())
        found["score"].append(abs(a[i, 4] - b[j, 4]))
        found["moved"] += bool(overlap < 0.9 and box.max() > 1)
        p, q = (row[len(FIELDS) :].reshape(-1, len(POINT_FIELDS)) for row in (a[i], b[j]))
        far = max(1.0, 0.01 * math.hypot(*((a[i, 2:4] - a[i, :2]) * scale)))
        here, there = ((points[:, 2] > 0) & np.isfinite(points).all(axis=1) for points in (p, q))
        both, move = here & there, (p[:, :2] - q[:, :2]) * scale
        seen = here | there
        found["keypoint"] += np.where(both, np.abs(move).max(axis=1), np.inf)[seen].tolist()
        found["keypoint_score"] += np.where(both, np.abs(p[:, 2] - q[:, 2]), np.inf)[seen].tolist()
        found["moved_points"] += int((~both | (np.hypot(*move.T) > far))[seen].sum())
    found["alone"] = [np.delete(a, [i for i, _, _ in together], axis=0), np.delete(b, [j for _, j, _ in together], axis=0)]
    for _ in range(sum(map(len, found["alone"]))):
        found["box"].append(math.inf)
        found["score"].append(math.inf)
    return found


def kinds_of(found: list[dict]) -> dict[str, np.ndarray]:
    """The values of each kind over several pictures. A kind with no value is not in the result."""
    joined = {kind: np.array([value for one in found for value in one[kind]]) for kind in KINDS}
    return {kind: values for kind, values in joined.items() if len(values)}


def largest(found: list[dict]) -> dict[str, float]:
    """The largest value of each kind over the pairs. A NaN stays."""
    return {kind: float(np.max(values[values != math.inf], initial=0.0)) for kind, values in kinds_of(found).items()}


def point_95(values: np.ndarray) -> float:
    """The smallest number that at least 95 % of the values do not exceed: with 140 values, the 133rd."""
    return float(np.sort(values)[math.ceil(0.95 * len(values) - 1e-9) - 1])


def clear_difference(found: list[dict]) -> dict:
    """The line for a clear difference: the mean of each score, and the shares of the detections and keypoints that differ."""
    values = kinds_of(found)
    means = {kind: float(v[v != math.inf].mean()) for kind, v in values.items() if kind.endswith("score") and (v != math.inf).any()}
    alone = sum(len(side) for one in found for side in one["alone"])
    rows, points = len(values.get("box", ())), len(values.get("keypoint", ()))
    bad, moved = alone + sum(one["moved"] for one in found), sum(one["moved_points"] for one in found)
    passes = all(mean <= 0.05 for mean in means.values()) and bad <= 0.1 * rows and moved <= 0.1 * points
    return {"passes": bool(passes), "score_means": means, "detections": [bad, rows], "one_side": alone, "keypoints": [moved, points]}
