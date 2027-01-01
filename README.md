# LibreYOLO Exporter

This repository brings models of [LibreYOLO](https://github.com/LibreYOLO/libreyolo) into
[FreeMoCap](https://github.com/freemocap/freemocap). It has two parts:

- **The FreeMoCap plugin** converts a model that you trained.
- **The exporter** converts the LibreYOLO26 detect and pose models that LibreYOLO publishes.

The two parts use the same convert step. The end result is ONNX files and a sidecar. A sidecar is a YAML file
that tells skellytracker, the tracker of FreeMoCap, how to run the model.

This project is not a product of LibreYOLO.

## The FreeMoCap plugin

**The plugin has no release yet.** The Plugins tab that installs it is also not in a release of FreeMoCap yet.

The plugin converts a LibreYOLO26 model that finds boxes (detect) or keypoints (pose). It takes the model from a training
folder or from a `.pt` file on your computer. It uses no network.

LibreYOLO does not save the names of the keypoints in a model, so the plugin asks you for them.

The plugin compares the converted model with the original on one picture. When the full-precision model does not
agree with the original, the plugin imports nothing.

A pose model gets its own pipeline. A detect model finds only boxes, so it needs a pipeline that FreeMoCap has already.

To make the zip of the plugin from this repository, run:

```
uv run python -m freemocap_plugin_kit.pack plugin temp/plugin
```

## The exporter

You need [uv](https://docs.astral.sh/uv/). Put the checkpoints of LibreYOLO26 in a folder. Then run the export two times, and
copy the files to the export root:

```
uv sync --project export-env
uv run --project export-env --no-sync python -m libreyolo_exporter.export.raw_export --family libreyolo26_detect --checkpoints <folder> --out temp/a
uv run --project export-env --no-sync python -m libreyolo_exporter.export.raw_export --family libreyolo26_detect --checkpoints <folder> --out temp/b
uv run python -m libreyolo_exporter.export.finalize --family libreyolo26_detect --runs temp/a temp/b --root exports --commit <commit>
uv run python -m libreyolo_exporter.sidecar.writer --family libreyolo26_detect --root exports
```

The sizes are `n`, `s`, `m`, `l` and `xl`. For the pose models, use `--family libreyolo26_pose` and the `-pose.pt` checkpoints.
The ONNX files are not in this repository.

To compare the files with LibreYOLO in skellytracker, use `libreyolo_exporter.parity.upstream` and then
`libreyolo_exporter.parity.host`. Their docstrings give the commands.

### The pipeline and the upload folder

`exports/pipelines/` has the pipeline `libreyolo26-rtmw-wholebody`: LibreYOLO26 finds a person, and RTMW finds 133 keypoints of the whole
body. `libreyolo_exporter.sidecar.pipeline` writes it.

`libreyolo_exporter.export.package` makes the folder that an upload to Hugging Face takes. It uploads nothing. Its docstring
gives the steps and the upload command.

## Work on this repository

```
uv sync
uv run pytest
```

`tests/check_exporter.py` and `tests/check_plugin.py` need LibreYOLO or the packed plugin. Their docstrings give the steps.
[`AGENTS.md`](AGENTS.md) has the rules of this repository.

## License

The code has the license AGPL-3.0-or-later ([`LICENSE`](LICENSE)). LibreYOLO has the license MIT. LibreYOLO gives the
LibreYOLO26 weights under Apache-2.0. The datasets of the training have their own terms.
