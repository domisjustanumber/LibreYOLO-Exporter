import hashlib
import json

import pytest
import yaml

from libreyolo_exporter.export.package import END, START, add_section, package
from libreyolo_exporter.export.publish import publish
from libreyolo_exporter.families import FAMILIES, load_family, sidecar_path


def write(tmp_path, verdict="converts", checked=("s1", "s3")):
    record, report = tmp_path / "record.json", tmp_path / "report.json"
    record.write_text(json.dumps({"files": [{"batch": b, "sha256": f"s{b}", "published": None} for b in (1, 3)]}), encoding="utf-8")
    native, source = ({"sha256": sha256} for sha256 in checked)
    report.write_text(json.dumps({"batch_conversion": verdict, "tuples": [{"source": source, "native": native}]}), encoding="utf-8")
    return record, report


def test_only_the_batch_3_files_are_published(tmp_path):
    record, report = write(tmp_path)
    publish(record, report)
    assert {f["batch"]: f["published"] for f in json.loads(record.read_text(encoding="utf-8"))["files"]} == {1: False, 3: True}


@pytest.mark.parametrize("change", [{"verdict": "to run"}, {"checked": ("other", "s3")}])
def test_another_verdict_and_other_files_are_refused(tmp_path, change):
    record, report = write(tmp_path, **change)
    before = record.read_bytes()
    with pytest.raises(ValueError):
        publish(record, report)
    assert record.read_bytes() == before


def test_the_card_keeps_the_text_of_other_models_and_gets_one_section():
    once = add_section("# Models\n\n## Other\n\ntext\n", "first")
    again = add_section(once + "\n## Later\n", "second")
    assert once.startswith("# Models\n\n## Other\n\ntext\n") and once.count(START) == 1
    assert "first" not in again and again.count(START) == again.count(END) == 1 and "## Later" in again


def small_root(root):
    """An export root with one small file for each family."""
    for name in FAMILIES:
        family = load_family(name)
        sidecar = sidecar_path(family, root)
        sidecar.parent.mkdir(parents=True)
        (sidecar.parent / "a.onnx").write_bytes(name.encode())
        digest = hashlib.sha256(name.encode()).hexdigest()
        sidecar.write_text(yaml.safe_dump({"sizes": {"n": {"onnx": {"precision_artifacts": {"fp32": {"filename": "a.onnx", "sha256": digest}}}}}}))
        for text in ("LICENSE", "NOTICE"):
            (sidecar.parent / text).write_text(text)
        record = root / "lineage" / f"{family.MODEL_ID}.json"
        record.parent.mkdir(exist_ok=True)
        record.write_text(json.dumps({"files": [{"path": "x/a.onnx", "sha256": digest, "published": True}, {"path": "x/b.onnx", "sha256": "0", "published": False}]}))
    pin = hashlib.sha256(sidecar_path(load_family("libreyolo26_detect"), root).read_bytes()).hexdigest()
    pipeline = root / "pipelines/libreyolo26-rtmw-wholebody.pipeline.yaml"
    pipeline.parent.mkdir()
    pipeline.write_text(yaml.safe_dump({"nodes": [{"id": "person", "params": {"sidecar_sha256": pin}}]}))
    card = root / "card.md"
    card.write_text("# Models\n")
    return card, pipeline


def test_the_folder_has_only_the_published_files(tmp_path):
    card, _ = small_root(tmp_path / "root")
    files = package(tmp_path / "root", card, tmp_path / "out")
    assert sorted(p for p in (tmp_path / "out").rglob("*") if p.is_file()) == sorted(files)
    assert sum(path.suffix == ".onnx" for path in files) == 2 and len(files) == 10
    with pytest.raises(FileExistsError):
        package(tmp_path / "root", card, tmp_path / "out")


def test_a_changed_file_and_a_pipeline_of_another_sidecar_are_refused(tmp_path):
    card, pipeline = small_root(tmp_path / "root")
    pipeline.write_text(pipeline.read_text().replace("sidecar_sha256: ", "sidecar_sha256: 0"))
    with pytest.raises(ValueError, match="pins an other sidecar"):
        package(tmp_path / "root", card, tmp_path / "out")
    card, _ = small_root(tmp_path / "second")
    (sidecar_path(load_family("libreyolo26_pose"), tmp_path / "second").parent / "a.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not have the SHA-256"):
        package(tmp_path / "second", card, tmp_path / "out")
