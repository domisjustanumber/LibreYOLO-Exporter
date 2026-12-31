"""Make the small models that `check_plugin.py` needs beside your two training folders. Run it in the environment of export-env/:

    uv run --project export-env --no-sync python tests/make_models.py <runs>
"""

import os
import sys
from pathlib import Path

import torch
from libreyolo.models.libreyolo26.nn import LibreYOLO26Model


class RunsCode:
    """The unpickler calls what this names. The plugin must refuse the file before that."""

    def __init__(self, path: str):
        self.path = path

    def __reduce__(self):
        return (os.mkdir, (self.path,))


def main() -> None:
    runs = Path(sys.argv[1]).resolve()
    content = torch.load(runs / "detect/weights/best.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(0)
    network = LibreYOLO26Model("n", 1, "pose", 17)
    coco = {**content, "task": "pose", "nc": 1, "names": {0: "person"}, "num_keypoints": 17, "keypoint_dim": 3, "model": network.state_dict()}
    (runs / "coco/weights").mkdir(parents=True, exist_ok=True)
    torch.save(coco, runs / "coco/weights/best.pt")
    bad = runs / "bad"
    bad.mkdir(exist_ok=True)
    torch.save({**content, "task": "segment"}, bad / "segment.pt")
    torch.save({**content, "model_family": "yolo9"}, bad / "yolo9.pt")
    (bad / "text.pt").write_text("not a model")
    torch.save({**content, "extra": RunsCode(str(bad / "code-ran"))}, bad / "code.pt")


if __name__ == "__main__":
    main()
