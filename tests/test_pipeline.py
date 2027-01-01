from pathlib import Path

import pytest
import yaml

from libreyolo_exporter.sidecar import pipeline

ROOT = Path(__file__).parents[1] / "exports"


def test_the_tracked_pipeline_is_the_built_in_with_another_detector(tmp_path):
    catalog = pytest.importorskip("skellytracker.core.pipelines.catalog")
    sidecar = "detectors/object_detectors/libreyolo26/libreyolo26.yaml"
    (tmp_path / sidecar).parent.mkdir(parents=True)
    (tmp_path / sidecar).write_bytes((ROOT / sidecar).read_bytes())
    written = pipeline.write_pipeline(tmp_path)
    assert written.read_bytes() == (ROOT / "pipelines" / written.name).read_bytes()
    built_in = yaml.safe_load((catalog.PACKAGE_PIPELINE_ROOT / f"{pipeline.BUILT_IN}.pipeline.yaml").read_text(encoding="utf-8"))
    ours = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert [a["id"] for a, b in zip(built_in["nodes"], ours["nodes"], strict=True) if a != b] == ["person"]
    assert ours["outputs"] == built_in["outputs"]
