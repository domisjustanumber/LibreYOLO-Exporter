# Repository Instructions

All new and changed documentation must use ASD-STE100 Simplified Technical English.

## Purpose

This repository exports the LibreYOLO26 detect and pose models of `libreyolo` to ONNX files and sidecars for skellytracker.
It also holds the converter plugin of FreeMoCap for models that a user trained.

| Path | Role |
|---|---|
| `libreyolo_exporter/families/` | The plain values of each family. `__init__.py` holds the settings that the families share. |
| `libreyolo_exporter/export/` | The convert step: `checkpoint.py` (safe read), `network.py` (the output rows), `convert.py`, `graph.py`, `compare.py`. The published export: `raw_export.py`, `finalize.py`. |
| `libreyolo_exporter/sidecar/` | `build.py` makes a sidecar. `writer.py` writes the sidecar of a family and loads it with skellytracker. |
| `libreyolo_exporter/parity/` | The parity run: `upstream.py` in `export-env/`, then `host.py` with skellytracker. |
| `export-env/` | The environment of LibreYOLO |
| `plugin/` | The plugin, with its own environment. It uses `export/` and `sidecar/build.py`. |
| `decisions/entries/` | The decisions |
| `HANDOFF.md` | The work that is left. Delete it when the work is done. |

## Rules

- Follow the exporter guide `exporter-guide/README.md` of https://github.com/domisjustanumber/skellyspecs, and for the plugin
  `specs/plugins/author-guide.md` of FreeMoCap.
- Use Python 3.13.18. Pin each dependency with `==`.
- Do not add an `onnxruntime` package to the root project. skellytracker brings ONNX Runtime.
- Never put an image, a checkpoint or an ONNX file in git.
- The sidecar writer writes each sidecar. Never write a sidecar by hand.
- The plugin reads a checkpoint only with `weights_only=True` and no permitted class. Do not open a model of a user with `LibreYOLO(...)`.
- After a change in `export/`, `sidecar/build.py` or `plugin/`, run `tests/check_plugin.py` and `tests/check_exporter.py`.
- The user decides each graph change, each release and each upload.
