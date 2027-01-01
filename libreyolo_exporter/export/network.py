"""The network with one output: a row for each candidate, before NMS.

LibreYOLO gives its boxes, its scores and its keypoints in separate outputs. The sidecar spec has no such form for a model
with keypoints, so this module puts them in one row: the box, the score, the class, and x, y and score of each keypoint.
"""

import torch
from libreyolo.models.libreyolo26.nn import ExportWrapper
from libreyolo.postprocess.libreyolo26 import fuse_quality


class TwoByTwoMax(torch.nn.Module):
    """`MaxPool2d(2, stride=1)` without a pool node: TensorRT gives wrong numbers for that node (ADR-1BZ2)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.maximum(x[:, :, :-1], x[:, :, 1:])
        return torch.maximum(x[..., :-1], x[..., 1:])


class RowsNetwork(torch.nn.Module):
    """Takes [B, 3, S, S] in RGB from 0 to 1, in float32 also in the fp16 file. Gives [B, rows, 6 + 3 * keypoints] in float32.

    A row has the best class of its cell. LibreYOLO can report a second class of the same cell.
    A pose model has the 300 best cells. LibreYOLO reports the class score joined with the quality that the network expects of
    its keypoints, but it applies its score limit to both the class score and the joined score. A host has one score for its
    limit, so the row has the lower of the two. Each limit then gives almost the same detections as in LibreYOLO: ADR-D3TV
    has the exceptions.
    """

    def __init__(self, network, size: str, image_size: int, half: bool = False):
        super().__init__()
        self.inner = ExportWrapper(network, (image_size, image_size)).eval()
        self.size, self.pose, self.is_half = size, network.task == "pose", half
        for block in list(self.inner.modules()):
            pool = getattr(block, "pool", None)
            if isinstance(pool, torch.nn.MaxPool2d) and (pool.kernel_size, pool.stride, pool.padding) == (2, 1, 0):
                block.pool = TwoByTwoMax()
        if half:
            self.inner.half()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        boxes, scores, *pose = self.inner(images.half() if self.is_half else images)
        score, best = scores.topk(1, dim=-1)  # one node, which each GPU EP has
        rows = [boxes, score, best.to(boxes.dtype)]
        if self.pose:
            keypoints, quality = pose
            rows[1] = torch.minimum(score, fuse_quality(score, quality, "pose", self.size))
            rows.append(keypoints.flatten(2))
        return torch.cat(rows, dim=-1)
