"""Make the folder that an upload to a Hugging Face model repository takes. It uploads nothing:

    uv run python -m libreyolo_exporter.export.package --root exports --card temp/card.md --out temp/upload

`--card` is the present `README.md` of the repository. The repository also holds models of other exporters, so the folder gets
that card with the section of `model_card.md` added. Get it again before each upload, so that no newer text is lost:

    curl -fL https://huggingface.co/domscott/freemocap-experimental/raw/main/README.md -o temp/card.md

The folder gets each published file of the lineage records, the sidecars, the licenses and the pipeline. Each ONNX file must have the
SHA-256 of its lineage record and of its sidecar, and the pipeline must pin the sidecar. Then, only with the word of the user:

    uvx hf upload domscott/freemocap-experimental temp/upload . --commit-message "Add LibreYOLO26 and its pipeline"
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from libreyolo_exporter.families import FAMILIES, load_family, sidecar_path
from libreyolo_exporter.sidecar.pipeline import PIPELINE_ID

CARD = Path(__file__).with_name("model_card.md")
START, END = "<!-- libreyolo26 -->", "<!-- /libreyolo26 -->"
LICENSES = ("LICENSE", "NOTICE")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_section(card: str, section: str) -> str:
    """The card with the section at its end, or in the place of the section of an earlier upload."""
    section = f"{START}\n{section.strip()}\n{END}\n"
    if START not in card:
        return f"{card.rstrip()}\n\n{section}"
    before, rest = card.split(START, 1)
    if END not in rest:
        raise ValueError(f"the card has {START} and no {END}")
    return before + section + rest.split(END, 1)[1].lstrip("\n")


def package(root: Path, card: Path, out: Path) -> list[Path]:
    """Write the folder and return its files. `out` must not exist, so that no old file goes into an upload."""
    files = {}
    for name in FAMILIES:
        family = load_family(name)
        sidecar = sidecar_path(family, root)
        listed = {
            item["filename"]: item["sha256"]
            for size in yaml.safe_load(sidecar.read_text(encoding="utf-8"))["sizes"].values()
            for item in size["onnx"]["precision_artifacts"].values()
        }
        record = json.loads((root / "lineage" / f"{family.MODEL_ID}.json").read_text(encoding="utf-8"))
        published = {Path(file["path"]).name: file["sha256"] for file in record["files"] if file["published"]}
        if published != listed:
            raise ValueError(f"{family.MODEL_ID}: the sidecar and the lineage record do not name the same published files")
        files |= {sidecar.parent / file: sha256 for file, sha256 in listed.items()}
        files |= {path: _sha256(path) for path in (sidecar, *(sidecar.parent / text for text in LICENSES))}
    pipeline = root / "pipelines" / f"{PIPELINE_ID}.pipeline.yaml"
    files[pipeline] = _sha256(pipeline)
    for node in yaml.safe_load(pipeline.read_text(encoding="utf-8"))["nodes"]:
        pin = node.get("params", {}).get("sidecar_sha256")
        if node["id"] == "person" and pin != _sha256(sidecar_path(load_family("libreyolo26_detect"), root)):
            raise ValueError("the pipeline pins an other sidecar. Run `sidecar.pipeline` again")
    text = add_section(card.read_text(encoding="utf-8"), CARD.read_text(encoding="utf-8"))

    out.mkdir(parents=True)
    written = []
    for source, sha256 in files.items():
        target = out / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if _sha256(target) != sha256:
            raise ValueError(f"{target.relative_to(out).as_posix()} does not have the SHA-256 {sha256}")
        written.append(target)
    (out / "README.md").write_text(text, encoding="utf-8", newline="\n")
    return [*written, out / "README.md"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--card", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    files = package(args.root, args.card, args.out)
    for path in files:
        print(path.stat().st_size, path.relative_to(args.out).as_posix())
    print(f"{len(files)} files, {sum(path.stat().st_size for path in files) / 1e6:.0f} MB. Nothing is uploaded")


if __name__ == "__main__":
    main()
