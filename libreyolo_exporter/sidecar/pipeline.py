"""Write the pipeline `libreyolo26-rtmw-wholebody`: the built-in pipeline of YOLOX and RTMW, with LibreYOLO26 as the detector.

    uv run python -m libreyolo_exporter.sidecar.pipeline --root exports

Only the node `person` differs from the built-in, so that a comparison of the two shows only the detector. Write the sidecar
first: the pipeline pins its SHA-256.
"""

import argparse
import hashlib
from pathlib import Path

import yaml

from libreyolo_exporter.families import libreyolo26_detect, sidecar_path

SCHEMA_VERSION = "2.0.0-alpha.3"
BUILT_IN = "yolox-rtmw-wholebody"
PIPELINE_ID = "libreyolo26-rtmw-wholebody"
NAME = "LibreYOLO26+RTMW"
SIZE = "m"
DESCRIPTION = """\
LibreYOLO26 person detector, then RTMW whole-body keypoints (133 points) for one person.

The pipeline yolox-rtmw-wholebody with another person detector. LibreYOLO26 finds 80 classes; the
pipeline keeps the class person and the row with the highest score. RTMW is the size l-256: the
large model with an input of 256 x 192 pixels. The detector runs on the first frame, then on the
frame after a lost person, and at the latest after 150 frames. On each other frame, the box comes
from the points of the previous frame. A One Euro filter smooths the box on each frame."""


def write_pipeline(root: Path) -> Path:
    """Write the pipeline file under the export root. Its source is the source of the sidecar."""
    from skellytracker.core.pipelines.catalog import PACKAGE_PIPELINE_ROOT

    pipeline = yaml.safe_load((PACKAGE_PIPELINE_ROOT / f"{BUILT_IN}.pipeline.yaml").read_text(encoding="utf-8"))
    if pipeline.pop("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"the built-in pipeline does not have schema_version {SCHEMA_VERSION}")
    data = sidecar_path(libreyolo26_detect, root).read_bytes()
    source = yaml.safe_load(data)["source"]
    pipeline |= {"pipeline_id": PIPELINE_ID, "name": NAME, "source": source, "description": DESCRIPTION}
    (person,) = (node for node in pipeline["nodes"] if node["id"] == "person")
    person["params"] = {
        "key": f"{libreyolo26_detect.MODEL_ID}@{source['name']}",
        "sidecar_sha256": hashlib.sha256(data).hexdigest(),
        "size": SIZE,
        "object_decode": {"keep_classes": ["person"]},
    }
    path = root / "pipelines" / f"{PIPELINE_ID}.pipeline.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(pipeline, sort_keys=False, allow_unicode=True, width=100)
    path.write_text(f'schema_version: "{SCHEMA_VERSION}"\n{body}', encoding="utf-8", newline="\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    print(write_pipeline(parser.parse_args().root))


if __name__ == "__main__":
    main()
