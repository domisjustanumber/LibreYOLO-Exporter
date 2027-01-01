# Model intake: libreyolo26-coco17

The template is `model-sidecars/templates/model-intake.md` of skellyspecs at the commit in the header. Each link to the upstream code goes to the commit of the release 1.10.0.

**Status: final.** The verdict is `describes`. The gate on the reference files passes for each file.

## Inputs before you start

| Input | Path, URL or command | Status |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6. The `dynamic` export, if you plan to publish it. "Publishing" in `model-sidecars/model-addition-workflow/validation-and-publishing.md` gives the exceptions | `exports/detectors/keypoint_detectors/libreyolo26/coco17/` (batch 3) and `exports/verification/libreyolo26-coco17/` (batches 1, 2 and 6). The files are not in git. | found |
| Input B of the batch-conversion check: `batch/inputs.yaml` with the script that writes `<size>.npy` for each size, with 6 different preprocessed images, and the SHA-256 of each file. The bundle does not hold the files. "Publishing" in `model-sidecars/model-addition-workflow/validation-and-publishing.md` tells when the check does not run | `batch/inputs.yaml` of this bundle; [`libreyolo_exporter/parity/batch_inputs.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/batch_inputs.py) | found |
| The upstream inference config (the test pipeline, not the training pipeline) | [`models/base/model.py:1668-1672`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/base/model.py#L1668-L1672) | found |
| The upstream preprocessing code | [`preprocess/libreyolo26.py:1-56`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L1-L56) | found |
| The upstream postprocessing code | [`postprocess/libreyolo26.py:32-86`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L32-L86) | found |
| One reference output of the upstream library on a known image | [`libreyolo_exporter/parity/upstream.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/upstream.py) writes it. It is not in this bundle. | found |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | rows LC1 to LC6 | found |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `libreyolo26-coco17` |
| Sizes | n, s, m, l, xl |
| Exporter repo | domisjustanumber/LibreYOLO-Exporter |
| Exporter commit | 2ae95ff47abc8f98786a982db0d2b0d66027612b |
| Upstream library and version | libreyolo 1.10.0 |
| Upstream config | the defaults of `predict`: [`models/base/model.py:1668-1672`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/base/model.py#L1668-L1672) |
| skellyspecs commit | 667fd9316195bd0f0397a23bcb8ba14d84b73b89 |
| skellytracker commit | db6483ca9ebd72d813825f3182eaae4074007410 |
| Spec version | 2.0.0 |
| Date | 2027-01-01 |

**ONNX files.** The paths start at `exports/`.

| File | Size | Batch | Precision | Use | SHA-256 |
|---|---|---|---|---|---|
| `verification/libreyolo26-coco17/libreyolo26-coco17-n_b1_fp32.onnx` | n | 1 | fp32 | verification-only | `0b3ecc7b3bc8f4ea7d34dd49da72fd3fb7d3a3c6e48d0776733910df59f7b675` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-n_b2_fp32.onnx` | n | 2 | fp32 | verification-only | `4883dfea7dd678a024abae57263cd560e436d3a689c3734e9d76f30751872269` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-n_b3_fp32.onnx` | n | 3 | fp32 | published | `ae86c81767ec8f74788df8936a10ddc406b1663c011d4b46f7b611000dfd8f85` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-n_b6_fp32.onnx` | n | 6 | fp32 | verification-only | `9e5a7522f5026baead7dea01ee672afb33e773991e15243766d2008d6f4eb7f5` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-n_b1_fp16.onnx` | n | 1 | fp16 | verification-only | `17c37784cc17b2eb38139cd2c84513e64a90b8c3f1f5fe00d2d8103c65747afa` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-n_b2_fp16.onnx` | n | 2 | fp16 | verification-only | `6fe1048a33ceb6efff012e0d819e9a7f97106588e2d4988e8038b8a211fb8cc7` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-n_b3_fp16.onnx` | n | 3 | fp16 | published | `d3eacdd6091b00a18bb2265ac4de235e977676da57831cbc145b0f2719c9635f` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-n_b6_fp16.onnx` | n | 6 | fp16 | verification-only | `95fe66296ff2d81d082a10662cb0bcb4d68dd3f674197e6fbbc89614d4d38a40` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-s_b1_fp32.onnx` | s | 1 | fp32 | verification-only | `45a8de041877951ecd075418e3d3cde725f97a72cb304a562f24431caa25c1b5` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-s_b2_fp32.onnx` | s | 2 | fp32 | verification-only | `eef101d012821bdd6cd7242d8dd72c0322a50879873a0306bcc36c68cae8fee6` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-s_b3_fp32.onnx` | s | 3 | fp32 | published | `3dc832731336a4d1ac5099ef4b10e30721e18f22b4f17f3e72b33dace0277096` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-s_b6_fp32.onnx` | s | 6 | fp32 | verification-only | `c8f74aaeb11eb33b2f1db0b968d155b887c6f5c41038ee732dfa5f02c03c2260` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-s_b1_fp16.onnx` | s | 1 | fp16 | verification-only | `5aef24f652e152906bd68b10018c8c0734dbf3ce0e36ce101b6e28d63e1858ba` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-s_b2_fp16.onnx` | s | 2 | fp16 | verification-only | `85aefba027e20f8f80f3e32b779666455eb6f3a9abf7cfead409165cbc3077bf` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-s_b3_fp16.onnx` | s | 3 | fp16 | published | `9488cb94112ab53d9748c7d7f3f04907129d2b41fd2aa946859ab13c20def1cf` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-s_b6_fp16.onnx` | s | 6 | fp16 | verification-only | `d1124442e5dc8aa47cec4b7be9a86561951e3be41148bdcecd8331f49e77abc7` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-m_b1_fp32.onnx` | m | 1 | fp32 | verification-only | `b947d80f91575fbb07efd928c7cb8e045741be1ef8391fc79a4afefdd1923d43` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-m_b2_fp32.onnx` | m | 2 | fp32 | verification-only | `f6476e7ebf7c3a78f5c1b9d64370534436c660736418e1665eecf17b99b4b792` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-m_b3_fp32.onnx` | m | 3 | fp32 | published | `bf56984ff78a4f3d121f7f4dd38246a65b810726fe3f83f712bb908b970f3457` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-m_b6_fp32.onnx` | m | 6 | fp32 | verification-only | `74daf9c52f8af7a60ed92f80aeb16efa694c41dd08a0fcaa12d6644b2647c98a` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-m_b1_fp16.onnx` | m | 1 | fp16 | verification-only | `90aba0c19c88f7d9c96822ba51896b64da933006c3b9994ce5b1778ef14ffabc` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-m_b2_fp16.onnx` | m | 2 | fp16 | verification-only | `b8181da3196f297c3ce6c40f8a5852ab66dbf61c4f9bd10d5a839440d1316f6a` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-m_b3_fp16.onnx` | m | 3 | fp16 | published | `b34cd8879ad444419067977ec3bc1c5dbcea318ef9fd413de666c2500ee351db` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-m_b6_fp16.onnx` | m | 6 | fp16 | verification-only | `52d06d8026b9910e3fe6cda7377f1b2ddaaefaaf42d0b02704668f5ca4fdf91e` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-l_b1_fp32.onnx` | l | 1 | fp32 | verification-only | `b8778df0688b76064f9e28405e0722c11bb96d1bc44848ddcede1d4a013870a9` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-l_b2_fp32.onnx` | l | 2 | fp32 | verification-only | `3e8af8919b3b708294d43dfe851a959d566f1dd19ec917172d045ff3166ccdb3` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-l_b3_fp32.onnx` | l | 3 | fp32 | published | `df4c076bb2f050dc88928863334715f8da08907d9b1da46338549b96ad4d7dcf` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-l_b6_fp32.onnx` | l | 6 | fp32 | verification-only | `beacd971dad960cd12e275fe18a92ce8b16fe49848ed19cbe5f7e7443b148742` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-l_b1_fp16.onnx` | l | 1 | fp16 | verification-only | `74e26b247acf029121a96323620e4425328cd19a4ae8a5995c6724f36c8de4bd` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-l_b2_fp16.onnx` | l | 2 | fp16 | verification-only | `13b24525cefaa9c111324e95184fa94edd0bd72c33163842eee5f4482e1d2ff5` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-l_b3_fp16.onnx` | l | 3 | fp16 | published | `0aa0102adea070b70759bf5a6561e8a31e31805d483287c59dd72fa3f45006a8` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-l_b6_fp16.onnx` | l | 6 | fp16 | verification-only | `b64f4af07042e8ffcc3c8eb8fda63249d9a72e4f3025c83509c077ad2740a44f` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-xl_b1_fp32.onnx` | xl | 1 | fp32 | verification-only | `2b09646d2ce387478d104e319a6be42729bd79d3588a3267a11787f7d2c367a3` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-xl_b2_fp32.onnx` | xl | 2 | fp32 | verification-only | `b8f2fb4a07f89c6dedd62d73257ee19fc0c2a646a38e95959900d722e8e19ccd` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-xl_b3_fp32.onnx` | xl | 3 | fp32 | published | `da46edb0e0e895f8199dd45d1f622cc261af9ad164e6b120716b6d810687f70b` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-xl_b6_fp32.onnx` | xl | 6 | fp32 | verification-only | `488fc31d31cd1fd97f1c152fe03130a7ff8d8b78b027bfc4538203a68a2bbe7d` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-xl_b1_fp16.onnx` | xl | 1 | fp16 | verification-only | `3dde3f2a678dc487a8dadfcc777b45f08d2ccf7fc37a334ae12abe166f7819e6` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-xl_b2_fp16.onnx` | xl | 2 | fp16 | verification-only | `0ca852024f1f1c431b7ee3b972719ad90e8daa4c0d19674329d85751187276a5` |
| `detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17-xl_b3_fp16.onnx` | xl | 3 | fp16 | published | `84e67802bd3e254ebf68044ea4de6c5ecf734180d517626266b86179087fd2de` |
| `verification/libreyolo26-coco17/libreyolo26-coco17-xl_b6_fp16.onnx` | xl | 6 | fp16 | verification-only | `decd466b2813101db3858c2e9b2b17cd7d6608d3b4b64774554496f1165e755b` |

## Property table

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | graph read with onnx 1.22.0 | `common.input` | `images` | exact | — |
| G2 | Input dtype | graph read with onnx 1.22.0: FLOAT in all 40 files | `common.input` | `fp32: float32`, `fp16: float32` | exact | — |
| G3 | Input layout | graph read with onnx 1.22.0: [B, 3, 640, 640]; [`preprocess/libreyolo26.py:48-50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L48-L50) | `common.input` | `not used` | exact | — |
| G4 | Input dims (batch, channels, height, width) for each size | graph read with onnx 1.22.0: [B, 3, 640, 640] for each size | `common.sizes_and_artifacts`, `common.input` | `shape: [-1, 3, 640, 640]` | exact | — |
| G5 | Output: name, dtype and shape | graph read with onnx 1.22.0: FLOAT, [B, 300, 57] for each size; [`libreyolo_exporter/export/network.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/network.py) | `common.outputs` | `detections`, `output_shapes: [[3, 300, 57]]` | exact | The exporter joins the outputs of `ExportWrapper` ([`models/libreyolo26/nn.py:623-656`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L623-L656)) in one output ([`decisions/entries/D3TV-convert-step-and-output-rows.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/D3TV-convert-step-and-output-rows.md), item 2). |
| G6 | Batch of each file: a static `N`, or dynamic | graph read with onnx 1.22.0: static 1, 2, 3 and 6 | `common.batching` (`batching.batch`), `common.sizes_and_artifacts` (Batch forms) | `batch: 3` | exact | — |
| G6a | Batch axis: dim 0 of each input and each output | graph read with onnx 1.22.0: dim 0 of `images` and of `detections` | `common.batching` | `not used` | exact | — |
| G6b | Batch conversion: the verdict of the batch-conversion check | The tool `batch`: the verdict `converts` ([`payloads/libreyolo26-coco17/batch/report.json`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/payloads/libreyolo26-coco17/batch/report.json)) | `common.batch_conversion` | `batch_conversion: {profile_id: static-batch-v1}` | exact | — |
| G7 | I/O dtype for each precision: the input and every output | graph read with onnx 1.22.0: FLOAT for the input and the output of each precision | `common.input`, `common.outputs` | float32 for each | exact | — |
| G8 | Normalization inside the graph (Sub, Div or Mul near the input) | [`preprocess/libreyolo26.py:50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L50): the division by 255 is not in the graph | `pre.normalize` | `unit_float` on the host | exact | — |
| G9 | NMS or TopK inside the graph (near the outputs) | graph read with onnx 1.22.0: no NonMaxSuppression; TopK 2 in 40 files | `post.object.decode` (Selection behaviour) | `selection: nms` | exact | — |
| G9a | Parameters of the NMS inside the graph: IoU threshold, score threshold and row caps, compared with the upstream test config | [`models/libreyolo26/nn.py:653`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L653): the graph of the upstream export keeps the 300 best cells. It has no IoU threshold and no score threshold. | `post.object.selection.none` | `not used` | exact | — |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | [`libreyolo_exporter/families/libreyolo26_pose/__init__.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/families/libreyolo26_pose/__init__.py) | `common.identity` | `libreyolo26-coco17` | exact | — |
| F2 | `role`: `object_detector`, `keypoint_detector`, or both | [`postprocess/libreyolo26.py:71-84`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L71-L84) | `common.identity` | `[object_detector, keypoint_detector]` | exact | — |
| F3 | Sizes, and what differs between them | The checkpoint names of the upstream pages on Hugging Face; [`libreyolo_exporter/families/libreyolo26_pose/__init__.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/families/libreyolo26_pose/__init__.py) | `common.sizes_and_artifacts` | `n`, `s`, `m`, `l`, `xl` | exact | — |
| F4 | One contract for all sizes: channel order, normalization, resize method, output semantics, selection mode, NMS parameters, classes | One pre- and postprocessing for each size ([`postprocess/libreyolo26.py:32`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L32)). The weight of the quality differs for each size, and the sidecar does not have it: row D6. | `common.sizes_and_artifacts` (family invariant) | one top level | exact | — |
| F5 | ONNX file names: `{model_id}-{size}_b{batch}_{precision}.onnx`, where `{batch}` is `batching.batch`, or `{model_id}-{size}_{precision}.onnx` for the batch `dynamic` | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.file_layout` | `libreyolo26-coco17-{size}_b3_{precision}.onnx` | exact | — |
| F6 | `display_name` (required) | [`libreyolo_exporter/families/libreyolo26_pose/__init__.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/families/libreyolo26_pose/__init__.py) | `common.identity` | `LibreYOLO26 Pose` | exact | — |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image that the upstream pipeline reads (BGR or RGB) | [`models/libreyolo26/model.py:184-189`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/model.py#L184-L189): an image of any size, loaded as RGB uint8 | `common.input` | `not used` | exact | — |
| T2 | Resize method | [`preprocess/libreyolo26.py:33-45`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L33-L45) | `common.input` (`input.resize`), `pre.resize.letterbox` | `letterbox` | exact | — |
| T3 | Target size `[height, width]` for each size | `input_size` 640 of each size | `common.input` (`input.resize`), `common.sizes_and_artifacts` | `[640, 640]` | exact | — |
| T4 | Scale factor: its formula, for example `min(T_w / src_w, T_h / src_h)` | [`preprocess/libreyolo26.py:22`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L22): one ratio, also above 1 | `pre.resize.letterbox` | `not used` | exact | — |
| T4a | Rounding of the scaled size | [`preprocess/libreyolo26.py:23`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L23): Python `round`, at least 1 | `pre.resize.letterbox` | `rounding: half_even` | exact | — |
| T4b | Arithmetic of the scale, the scaled size and the offsets: float32 or float64, and the order of the operations | [`preprocess/libreyolo26.py:22-23`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L22-L23): Python float64, ratio first and then the product | `pre.resize.letterbox` | `not used` | exact | — |
| T5 | Position of the image on the canvas | [`preprocess/libreyolo26.py:24`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L24): `(input - new) // 2` on the left and on top; the rest goes to the right and the bottom | `pre.resize.letterbox` | `pad_position: center` | exact | — |
| T5a | `fit` geometry: a scale that is not rounded, offsets `left` and `top` that are centred and fractional, and one warp matrix `M` | the method is `letterbox` | `pre.resize.fit` | `not used` | exact | — |
| T6 | Pad value or border value | [`preprocess/libreyolo26.py:15`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L15): 114 for each channel | `common.input` (`pad_value`), `pre.resize.affine_crop` (`crop_policy.pad_value`) | `pad_value: 114` | exact | — |
| T7 | Interpolation filter, and no antialias | [`preprocess/libreyolo26.py:42`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L42): `INTER_LINEAR` | `pre.resize.interpolation` | `interpolation: linear` | exact | — |
| T7a | Resize call and its pixel-centre convention | [`preprocess/libreyolo26.py:42`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L42): `cv2.resize` | `pre.resize.letterbox`, `pre.resize.interpolation` | `not used` | exact | — |
| T7b | Dtype of the image when the upstream resizes and pads it | [`preprocess/libreyolo26.py:43`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L43): uint8 until the normalization | `pre.resize.interpolation` | `compute_dtype` omitted (default `uint8`) | exact | — |
| T8 | Crop policy: expand ratio and aspect ratio | the method is `letterbox` | `pre.resize.affine_crop` | `not used` | exact | — |
| T9 | Channel order of the tensor that the model consumes | [`preprocess/libreyolo26.py:54-55`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L54-L55) | `common.input`, `pre.normalize` | `color_format: rgb` | exact | — |
| T10 | Normalization for each precision | [`preprocess/libreyolo26.py:50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L50): float32 division by 255 | `pre.normalize` | `normalization: unit_float` | exact | — |
| T11 | Layout change (HWC to CHW) and cast to `input.dtype` | [`preprocess/libreyolo26.py:50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L50) | `common.input`, `pre.normalize` (Cast to `input.dtype`) | float32 for each precision | exact | — |
| T12 | Order of the steps: the upstream order compared with the order of the spec | [`preprocess/libreyolo26.py:48-50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L48-L50): resize, pad, layout, normalization | `pre.normalize` | `not used` | exact | — |

### Outputs and decode

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| D1 | Semantic of each output | [`libreyolo_exporter/export/network.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/network.py) | `common.outputs`, `post.object.outputs` | `packed_detections` | exact | — |
| D2 | Fields of a detection row | [`libreyolo_exporter/export/network.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/network.py); [`models/libreyolo26/nn.py:359-360`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L359-L360): xyxy. 51 keypoint columns come after the 6 columns. | `post.object.outputs`, `post.object.decode` | `fields: [x1, y1, x2, y2, score, class_index]`, `box_format: xyxy` | exact | — |
| D3 | Box space: model-input pixels or normalized | [`models/libreyolo26/nn.py:366-369`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L366-L369): the boxes are in pixels of the input | `post.object.decode`, `post.unprojection` | `box_space: pixel` | exact | — |
| D4 | Selection: graph-final rows | [`postprocess/libreyolo26.py:62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L62) and [`postprocess/libreyolo26.py:94-100`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L94-L100): hard NMS for each class | `post.object.decode` (`selection`), `post.object.selection.nms` | `selection: nms` | exact | — |
| D5 | Score activation: sigmoid inside the graph or on the host | [`models/libreyolo26/nn.py:360`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L360): in the graph | `post.object.decode`, `post.object.selection.top_k` (`score_activation`) | `not used` | exact | — |
| D6 | Score source and class source | [`postprocess/libreyolo26.py:65-69`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L65-L69): the upstream joins the class score with the quality of the pose, and drops a row with a joined score below the limit. The row of the graph has the class score | `post.object.decode`, `post.object.selection.top_k` (`class_logits_output`) | `score_field: score`, `class_field: class_index` | near-miss | Accepted by the user for this model: [`decisions/entries/D3TV-convert-step-and-output-rows.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/D3TV-convert-step-and-output-rows.md), item 3. The score of the row is the class score of LibreYOLO. LibreYOLO reports the joined score, `class ** (1 - w) * quality ** w` ([`postprocess/libreyolo26.py:89-91`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L89-L91)). It keeps its candidates by the class score ([`postprocess/libreyolo26.py:57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L57)) and gives it to the NMS ([`postprocess/libreyolo26.py:62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L62)). Measured with [`libreyolo_exporter/parity/gate.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gate.py) and [`libreyolo_exporter/parity/reference.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/reference.py), over all images: the mean difference of the two scores is 0.099 to 0.121 for the five sizes, and the largest is 0.360. No detection is missing or extra. |
| D7 | Thresholds from the upstream test config: NMS IoU, NMS score and the box-size filter (mmdet `min_bbox_size`), final confidence | [`models/base/model.py:1668-1669`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/base/model.py#L1668-L1669): confidence 0.25, IoU 0.45. No size filter exists. | `post.object.selection.nms` (`nms`), `post.object.decode` (`min_box_size`, `min_score`) | `min_score: 0.25`, `iou_threshold: 0.45`, `score_threshold: 0.01` | exact | `score_threshold` is a choice of the exporter, so that a caller can use a lower limit. Hard NMS gives the same rows above each limit. `val` of the upstream uses the IoU 0.7 ([`postprocess/libreyolo26.py:26`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L26)) and the confidence 0.001: the published scores are with these values. |
| D8 | Threshold comparison | [`postprocess/libreyolo26.py:57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L57): `>` on float32 scores | `post.object.decode` (Selection behaviour) | strict `>` of the spec | exact | — |
| D9 | Row limits: graph-final row count | [`postprocess/libreyolo26.py:41`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L41) and [`postprocess/libreyolo26.py:62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L62): 300 rows after the NMS | `post.object.selection.none`, `post.object.selection.top_k`, `post.object.selection.nms` | `post_nms_top_k: 300` | exact | The upstream also has a limit of 10 000 candidates before the NMS. The graph gives 300 rows, so it cannot be reached. |
| D10 | Classes: `object.classes` (the class names in model index order) and `object.decode.keep_classes` (the classes that the host keeps) | the metadata of each checkpoint: one name, `person` | `post.object.decode` | `person`, no `keep_classes` | exact | — |
| D11 | Unprojection of boxes and keypoints to the source image (the inverse of the resize method) | [`postprocess/libreyolo26.py:53-54`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L53-L54) and [`postprocess/libreyolo26.py:82-83`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L82-L83): subtract the pad, then divide each axis by the one unrounded ratio | `post.unprojection`, `pre.resize.letterbox` (Inverse), `post.keypoint.decode.coordinate` | `not used` | near-miss | The spec divides each axis by its own scale, from the rounded size. Accepted by the user in ADR-63WC, item 1 ([`decisions/entries/63WC-accepted-differences-of-the-box-positions.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/63WC-accepted-differences-of-the-box-positions.md)). Measured on 19 pictures with [`libreyolo_exporter/parity/unprojection.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/unprojection.py): pictures that reach it: 4 (n), 4 (s), 4 (m), 4 (l), 4 (xl). The largest difference is 0.499 model-input px. With the scale of the spec on the two sides it is 0.00285 px. The same inverse is in the list "Spec defects" of `model-sidecars/decisions/open-work.md`. |
| D12 | Box clamp to the source image | [`postprocess/libreyolo26.py:113-116`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L113-L116): x to [0, W], y to [0, H] | `post.object.decode` | `clamp_boxes: true`, `min_box_size: 0` | near-miss | The upstream drops a box with no area before the NMS ([`postprocess/libreyolo26.py:55-57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L55-L57)). The host does it after the NMS. Accepted by the user in ADR-63WC, item 2 ([`decisions/entries/63WC-accepted-differences-of-the-box-positions.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/63WC-accepted-differences-of-the-box-positions.md)). No picture of the set reaches it: no detection is missing and none is extra. On a constructed input ([`decisions/scripts/63wc_box_in_the_padding.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/scripts/63wc_box_in_the_padding.py)), a false box in the padding suppresses a real box with the IoU 0.65. |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | [`postprocess/libreyolo26.py:74-84`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L74-L84): the full image gives each row with its keypoints | `post.keypoint.schema` | `bottom_up` | exact | — |
| K2 | `point_names` in native output order | [`data/pose_metadata.py:10-28`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/data/pose_metadata.py#L10-L28) | `post.keypoint.schema` (`keypoint.point_names`) | 17 names | exact | — |
| K3 | Skeletons: named skeletons and their edges | [`data/pose_metadata.py:32-52`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/data/pose_metadata.py#L32-L52): 19 index pairs, written as names in the same order | `post.keypoint.schema` (`keypoint.skeletons`) | one skeleton `coco_17`, 19 edges | exact | `coco_17` is a choice of the exporter. |
| K4 | Output geometry | [`models/libreyolo26/nn.py:655-656`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L655-L656) | `post.keypoint.schema` (`keypoint.geometry`, `keypoint.decode`), `post.keypoint.decode.coordinate` | `geometry: 2d`, `method: coordinate` | exact | — |
| K5 | Keypoint axis and keypoint count of each pose output | the output is `packed_detections` | `post.keypoint.schema` (`keypoint_axis`, `keypoint_count`) | `not used` | exact | — |
| K6 | Bottom-up row alignment: pose row `q` belongs to detection row `q` | graph read with onnx 1.22.0: the keypoints are columns of the detection row | `post.keypoint.bottom_up` | `not used` | exact | — |
| K7 | Keypoints packed into the detection row | graph read with onnx 1.22.0: [B, 300, 57] = 6 + 17 x 3 | `post.keypoint.bottom_up` | `packed_keypoints: {offset: 6, components: [x, y, score]}` | exact | — |
| K8 | Keypoint score: its source, and its activation | [`models/libreyolo26/nn.py:496`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L496): the sigmoid is in the graph | `post.keypoint.decode.coordinate`, `post.keypoint.bottom_up`, `post.keypoint.schema` (Decoded keypoints) | `score` in `components` | exact | — |
| K10 | Overlay (optional) | the overlay is optional | `post.keypoint.overlay` | omitted | exact | — |
| K11 | Landmark schema | the names and their order equal the schema; `load_sidecar` checks it | `post.keypoint.schema` (`keypoint.landmark_schema`), `post.keypoint.landmark_schema`, `post.keypoint.canonical_mapping` | `COCO17` | exact | — |
| K12 | Score map of a `simcc` model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.score_map` | `not used` | exact | — |
| K13 | Keypoint clamp to the source image | [`postprocess/libreyolo26.py:82-83`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L82-L83): x to [0, W], y to [0, H] | `post.keypoint.schema` | `clamp_keypoints: true` | exact | — |
| K14 | Crop score of a top-down model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.schema` | `not used` | exact | — |
| K15 | Binary class of a top-down model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.schema` | `not used` | exact | — |
| K16 | Depth `z` of a `3d` model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.schema` | `not used` | exact | — |

### License

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys: `model` and `training_data`, and `training_data_unknown_reason` only with `training_data: unknown` | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `common.license` | `model` and `training_data` | exact | — |
| LC2 | License of the weights | [LICENSE_NOTICE.txt](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/weights/LICENSE_NOTICE.txt): Apache-2.0 | `common.license` | `Apache-2.0` | exact | The code of the upstream library is MIT. |
| LC3 | The datasets of the training run | [LICENSE_NOTICE.txt](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/weights/LICENSE_NOTICE.txt) | `common.license` | COCO 2017 (train2017), `use: training` | exact | — |
| LC4 | The datasets of each checkpoint that the training started from | [LICENSE_NOTICE.txt](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/weights/LICENSE_NOTICE.txt) | `common.license` | Objects365 and ImageNet-1K, `use: pretraining` | exact | — |
| LC5 | License of each dataset | COCO: [terms of use](https://cocodataset.org/#termsofuse). Objects365: its [download page](https://www.objects365.org/download.html) says that the dataset is for academic purposes only. ImageNet: its [access terms](https://www.image-net.org/download.php). | `common.license` | `CC-BY-4.0 AND LicenseRef-COCO-Images`, `CC-BY-4.0 AND LicenseRef-Objects365-Terms`, `LicenseRef-ImageNet-Terms` | exact | This row does not say what the terms mean for a user of the weights. |
| LC6 | Each `unknown` value and its reason: a license object with `id: unknown` and `unknown_reason`, or `training_data: unknown` and `training_data_unknown_reason` | no value is unknown | `common.license` | `not used` | exact | — |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` is the int `3`, the int `1` or the string `dynamic`, once for the sidecar | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `common.batching` (`batching.batch`), `common.sizes_and_artifacts` (`sizes.<size>.onnx`) | `batch: 3` | exact | — |
| Y2 | `schema_version` is the open target as a quoted string, for example `"2.0.0-alpha.2"` | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.versioning` | `"2.0.0-alpha.2"` | exact | — |
| Y3 | Each size contains only `input.shape`, `input.resize.target_size`, `onnx` and `score_map` | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `common.sizes_and_artifacts` | only these keys | exact | — |
| Y4 | No `null` values | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.composition` | no `null` | exact | — |
| Y5 | Each `$ref` path resolves and stays inside `{sidecar_root}` | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.composition` | no `$ref`, no `base` | exact | — |
| Y6 | Each key is a key that the spec defines | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.composition` | only keys of the spec | exact | — |
| Y7 | A top-level `source`; a `sha256` on every `$ref` and every `filename` artifact; UTF-8 without BOM; LF line endings | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `common.identity` (`source`), `format.composition` (Reference hashes), `common.sizes_and_artifacts` (`sha256`) | `source`, `sha256`, UTF-8, LF | exact | — |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path: `<export root>/detectors/object_detectors/{family}/{model_id}.yaml` for the `role` `[object_detector]`, where `{family}` is the `model_id`; or `<export root>/detectors/keypoint_detectors/{family}/{group}/{model_id}.yaml` for a `role` with `keypoint_detector`, also with both roles | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.file_layout` (Storage layout) | `exports/detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17.yaml` | exact | — |
| L2 | The ONNX files are in the same folder as the sidecar | [`libreyolo_exporter/export/finalize.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/finalize.py) | `format.file_layout` (File pairing rules) | same folder | exact | — |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Rectangular canvas of `predict` | [`models/libreyolo26/model.py:178-189`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/model.py#L178-L189): `predict` makes a rectangle and not a square | `pre.resize.letterbox` | `not used` | out of scope | A choice of the caller. The static export has a square input, as `val` and the export of the upstream have. |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file | [`exports/detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17.yaml`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/exports/detectors/keypoint_detectors/libreyolo26/coco17/libreyolo26-coco17.yaml) |
| Exporter code that writes it | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) |
| Is the file tracked in git? | yes |
| Export command | `uv run python -m libreyolo_exporter.sidecar.writer --family libreyolo26_pose --root exports` |
| Differences from the spec reference example of the same family | no example |
| Rows that are `unverified` | none |

**Draft.** none

## Validation checklist

`write_sidecar` calls `load_sidecar` of skellytracker.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1` | pass | `load_sidecar` in `write_sidecar` |
| Identity and composition | `V-format.versioning-2` | n/a until a final release loads the target | the open target is `2.0.0` |
| Identity and composition | `V-format.composition-1`, `V-format.composition-2`, `V-format.composition-3`, `V-format.composition-4`, `V-format.composition-5`, `V-format.composition-6` | pass | `load_sidecar` in `write_sidecar` |
| Identity and composition | `V-common.identity-1`, `V-common.identity-2`, `V-common.identity-3`, `V-common.identity-4`, `V-common.identity-5`, `V-common.identity-6`, `V-common.identity-7`, `V-common.identity-8`, `V-common.identity-9` | pass | `load_sidecar` in `write_sidecar` |
| License | `V-common.license-1`, `V-common.license-2`, `V-common.license-3`, `V-common.license-4`, `V-common.license-5`, `V-common.license-6`, `V-common.license-7` | pass | `load_sidecar` in `write_sidecar` |
| Sizes and artifacts | `V-common.sizes_and_artifacts-1`, `V-common.sizes_and_artifacts-2`, `V-common.sizes_and_artifacts-3`, `V-common.sizes_and_artifacts-4`, `V-common.sizes_and_artifacts-5`, `V-common.sizes_and_artifacts-6`, `V-common.sizes_and_artifacts-7`, `V-common.sizes_and_artifacts-8`, `V-common.sizes_and_artifacts-9`, `V-common.sizes_and_artifacts-10`, `V-common.sizes_and_artifacts-11`, `V-common.sizes_and_artifacts-12` | pass | `load_sidecar` in `write_sidecar` |
| Sizes and artifacts | `V-common.batch_conversion-1`, `V-common.batch_conversion-2`, `V-common.batch_conversion-3` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-common.input-1`, `V-common.input-2`, `V-common.input-3`, `V-common.input-4`, `V-common.input-5` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-pre.normalize-1`, `V-pre.normalize-2`, `V-pre.normalize-3` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-pre.resize.interpolation-1`, `V-pre.resize.interpolation-2`, `V-pre.resize.interpolation-3` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-pre.resize.letterbox-1` | pass | `load_sidecar` in `write_sidecar` |
| Outputs (common) | `V-common.outputs-1`, `V-common.outputs-2`, `V-common.outputs-3`, `V-common.outputs-4` | pass | `load_sidecar` in `write_sidecar` |
| Detection | `V-post.object.outputs-1`, `V-post.object.outputs-2`, `V-post.object.outputs-3`, `V-post.object.outputs-4` | pass | `load_sidecar` in `write_sidecar` |
| Detection | `V-post.object.decode-1`, `V-post.object.decode-2`, `V-post.object.decode-3`, `V-post.object.decode-4`, `V-post.object.decode-5`, `V-post.object.decode-8`, `V-post.object.decode-9`, `V-post.object.decode-10`, `V-post.object.decode-11` | pass | `load_sidecar` in `write_sidecar` |
| Detection | `V-post.object.selection.nms-1`, `V-post.object.selection.nms-2` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-1` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-3`, `V-post.keypoint.schema-4`, `V-post.keypoint.schema-5` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-7` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-9`, `V-post.keypoint.schema-10`, `V-post.keypoint.schema-11`, `V-post.keypoint.schema-12`, `V-post.keypoint.schema-13` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.landmark_schema-1`, `V-post.keypoint.landmark_schema-2`, `V-post.keypoint.landmark_schema-3` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.bottom_up-2`, `V-post.keypoint.bottom_up-3` | pass | `load_sidecar` in `write_sidecar` |
| Pose | the other rules of `post.keypoint.*` | not used | the sidecar has none of their fields |
| Overlay | not used | not used | the sidecar has no overlay |

**Checks of the exporter.**

| Check | Script or command | Result |
|---|---|---|
| Unit tests | `uv run pytest` | pass |

## Parity proof

The ONNX host is the skellytracker package. The exporter has no host implementation, so this bundle has no `vector-runs.yaml`.

**Parity result.** The gate and the comparison with the original ran on 19 pictures ([`libreyolo_exporter/parity/gate.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gate.py) and [`libreyolo_exporter/parity/reference.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/reference.py)), on the CPU EP at batch 3 with 3 threads on the two sides. The reference has each accepted difference. Positions are in pixels of the model input. For an fp32 file, the column "95 % point" has the value of `final_limit`, because its limit is for each value. The reference files are in `parity/`. This run used skellytracker 92e6a912b92791816b3ad8866fca8845c273f91f, the version that the exporter pins.

| File | box: 95 % point, largest | keypoint: 95 % point, largest | score: 95 % point, largest | keypoint_score: 95 % point, largest | One side only | Clear difference, all pictures: score means, detections, keypoints | Result |
|---|---|---|---|---|---|---|---|
| n fp32 | 0.000397, 0.000397 | 0.003754, 0.003754 | 0.000003, 0.000003 | 0.000006, 0.000006 | 0 | 0.0000, 0.0000; 0 of 62; 0 of 1054 | pass |
| n fp16 | 0.495697, 1.208130 | 0.243042, 3.254883 | 0.002798, 0.004050 | 0.002442, 0.012544 | 0 | 0.0008, 0.0005; 0 of 62; 0 of 1054 | pass |
| s fp32 | 0.000275, 0.000275 | 0.000427, 0.000427 | 0.000003, 0.000003 | 0.000005, 0.000005 | 0 | 0.0000, 0.0000; 0 of 73; 0 of 1241 | pass |
| s fp16 | 0.129395, 0.237213 | 0.099670, 0.893372 | 0.001969, 0.002326 | 0.001479, 0.004128 | 0 | 0.0005, 0.0003; 0 of 73; 0 of 1241 | pass |
| m fp32 | 0.000153, 0.000153 | 0.001144, 0.001144 | 0.000003, 0.000003 | 0.000007, 0.000007 | 0 | 0.0000, 0.0000; 0 of 79; 0 of 1343 | pass |
| m fp16 | 0.075806, 0.788696 | 0.056946, 1.024292 | 0.000856, 0.001287 | 0.000982, 0.083711 | 0 | 0.0003, 0.0003; 0 of 79; 0 of 1343 | pass |
| l fp32 | 0.000244, 0.000244 | 0.001160, 0.001160 | 0.000002, 0.000002 | 0.000006, 0.000006 | 0 | 0.0000, 0.0000; 0 of 82; 0 of 1394 | pass |
| l fp16 | 0.137177, 0.287292 | 0.067625, 2.442322 | 0.001094, 0.001607 | 0.001206, 0.004042 | 0 | 0.0003, 0.0003; 0 of 82; 1 of 1394 | pass |
| xl fp32 | 0.000244, 0.000244 | 0.000977, 0.000977 | 0.000002, 0.000002 | 0.000004, 0.000004 | 0 | 0.0000, 0.0000; 0 of 77; 0 of 1309 | pass |
| xl fp16 | 0.192139, 0.242310 | 0.059723, 0.625641 | 0.001119, 0.001248 | 0.001431, 0.005450 | 0 | 0.0003, 0.0003; 0 of 77; 0 of 1309 | pass |

An earlier run compares the files with the detections of LibreYOLO with no accepted scale.

| Size | Precision | Score limit | Detections | Missing | Extra | Largest px before NMS | Largest score difference before NMS | Largest px after NMS |
|---|---|---|---|---|---|---|---|---|
| n | fp32 | 0.25 | 62 | 0 | 0 | 0.4983 | 0.000007 | 0.4983 |
| n | fp16 | 0.25 | 62 | 0 | 0 | 3.2558 | 0.012541 | 3.2558 |
| s | fp32 | 0.25 | 73 | 0 | 0 | 0.4993 | 0.000005 | 0.4993 |
| s | fp16 | 0.25 | 73 | 0 | 0 | 0.8933 | 0.004127 | 0.8933 |
| m | fp32 | 0.25 | 79 | 0 | 0 | 0.4986 | 0.000007 | 0.4986 |
| m | fp16 | 0.25 | 79 | 0 | 0 | 1.0245 | 0.003263 | 1.0245 |
| l | fp32 | 0.25 | 82 | 0 | 0 | 0.4981 | 0.000007 | 0.4981 |
| l | fp16 | 0.25 | 82 | 0 | 0 | 2.4424 | 0.004042 | 2.4424 |
| xl | fp32 | 0.25 | 77 | 0 | 0 | 0.4972 | 0.000005 | 0.4972 |
| xl | fp16 | 0.25 | 77 | 0 | 0 | 0.6257 | 0.005449 | 0.6257 |
| n | fp32 | 0.05 | 128 | 0 | 0 | 0.4983 | 0.000016 | 0.4983 |
| n | fp16 | 0.05 | 128 | 4 | 3 | 18.1755 | 0.018407 | 3.2558 |
| s | fp32 | 0.05 | 123 | 0 | 0 | 0.4993 | 0.000009 | 0.4993 |
| s | fp16 | 0.05 | 123 | 1 | 0 | 1.0385 | 0.004197 | 1.0385 |
| m | fp32 | 0.05 | 122 | 0 | 0 | 0.4986 | 0.000007 | 0.4986 |
| m | fp16 | 0.05 | 122 | 0 | 0 | 3.1162 | 0.004124 | 3.1162 |
| l | fp32 | 0.05 | 120 | 0 | 0 | 0.4981 | 0.000007 | 0.4981 |
| l | fp16 | 0.05 | 120 | 0 | 0 | 2.4424 | 0.004042 | 2.4424 |
| xl | fp32 | 0.05 | 114 | 0 | 0 | 0.4972 | 0.000005 | 0.4972 |
| xl | fp16 | 0.05 | 114 | 0 | 0 | 4.0449 | 0.005449 | 4.0449 |

| Item | Value |
|---|---|
| Gates, set before the run | those of `parity.md`: `final_limit` with no margin, 0.05 px and 0.001 for fp32, 1 px and 0.01 at the 95 % point for fp16, and the line of a clear difference |
| Test images | 13 pictures of COCO and 6 made pictures: a crop at the bottom, a flat gray, and sizes that the resize rounds down and up |
| Branches that no real image reaches | Row D12: a box with no area |
| Upstream reference | libreyolo 1.10.0, torch on the CPU: [`libreyolo_exporter/parity/upstream.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/upstream.py), with the defaults of `predict` and the confidence of the table, and a square input |
| Chain reference | none: the upstream library gives the final output of this one model |
| Chain run | not applicable |
| Negative controls of the chain run | not applicable |
| Export error | in the first table above, with 3 threads. No drift run: no kind is above its limit |
| Preprocessed input | not measured as an own value |
| Row count for each image | the columns Missing and Extra |
| Boxes, scores and classes | in the table above |
| Keypoints and keypoint scores | in the table above |
| Final outputs of another role | not used |
| Result | pass, for each of the 10 files |
| Script path in the exporter repo | [`libreyolo_exporter/parity/host.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/host.py), [`libreyolo_exporter/parity/upstream.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/upstream.py), [`libreyolo_exporter/parity/unprojection.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/unprojection.py) |
| Exporter commit of the script | 2ae95ff47abc8f98786a982db0d2b0d66027612b |
| Command | in the docstring of each script |

## Batch conversion check

| Item | Value |
|---|---|
| Verdict | converts |
| Forced fallback form | `null` |
| No static graph | `null` |
| Reason, for `to run` | `null` |
| Failed tuples | none of 30 |
| Published batch form | b3 |
| Dynamic check (V6) | not used |
| Command and versions | `intake_gate.py batch` of skellytracker db6483ca9ebd72d813825f3182eaae4074007410, versions in `batch/report.json`. [`libreyolo_exporter/parity/batch_inputs.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/batch_inputs.py) writes input B. |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 20 |
| Newest opset that both support | 20: the limit of the TorchScript exporter of torch (ADR-9ADW) |
| Each opset that you tried | [`decisions/entries/9ADW-opset-20.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/9ADW-opset-20.md) |
| Reason for an older opset | none |
| Nodes on the CPU EP for each fp32 file and each fp16 file | 0 for each fp32 file on `cuda`, `trt-rtx` and `directml`, and for each fp16 file on `cuda` and `trt-rtx`, at batch 3. `coreml`: `to run`, because the exporter has no Mac |
| How you got the counts | [`libreyolo_exporter/parity/gpu.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gpu.py) on an RTX 3070, ONNX Runtime 1.30.0, 2026-12-31 |
| fp16 against fp32 for each fp16 file and deciding EP | in the table below. The reference is the fp32 file on the CPU EP. The limits are those of `validation-and-publishing.md` |
| fp32 on a GPU EP against fp32 on the CPU EP | in the table below, at batch 3, on an RTX 3070. Each file passes |
| Overflow test of each fp16 file | n: 5320; s: 2259; m: 2028; l: 2032; xl: 13180. The limit is 32752. Each file passes. |

| Size | Precision | EP | Pairs | One-side detections | Detections that fail | Keypoints that fail | Mean of the row score | Mean of the keypoint score | Lost inputs | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| n | fp32 | `cuda` | 62 | 0 | 0 | 7 of 1054 | 0.00037 | 0.00038 | 0 | pass |
| n | fp32 | `trt-rtx` | 62 | 0 | 0 | 1 of 1054 | 0.00128 | 0.00061 | 0 | pass |
| n | fp32 | `directml` | 62 | 0 | 0 | 0 of 1054 | 0.00000 | 0.00000 | 0 | pass |
| n | fp16 | `cuda` | 62 | 0 | 0 | 7 of 1054 | 0.00085 | 0.00071 | 0 | pass |
| n | fp16 | `trt-rtx` | 62 | 0 | 0 | 5 of 1054 | 0.00169 | 0.00107 | 0 | pass |
| s | fp32 | `cuda` | 73 | 0 | 0 | 2 of 1241 | 0.00035 | 0.00038 | 0 | pass |
| s | fp32 | `trt-rtx` | 73 | 0 | 0 | 1 of 1241 | 0.00056 | 0.00036 | 0 | pass |
| s | fp32 | `directml` | 73 | 0 | 0 | 0 of 1241 | 0.00000 | 0.00000 | 0 | pass |
| s | fp16 | `cuda` | 73 | 0 | 0 | 2 of 1241 | 0.00076 | 0.00075 | 0 | pass |
| s | fp16 | `trt-rtx` | 73 | 0 | 0 | 9 of 1241 | 0.00135 | 0.00095 | 0 | pass |
| m | fp32 | `cuda` | 79 | 0 | 0 | 0 of 1343 | 0.00025 | 0.00020 | 0 | pass |
| m | fp32 | `trt-rtx` | 79 | 0 | 0 | 3 of 1343 | 0.00052 | 0.00046 | 0 | pass |
| m | fp32 | `directml` | 79 | 0 | 0 | 0 of 1343 | 0.00000 | 0.00000 | 0 | pass |
| m | fp16 | `cuda` | 79 | 0 | 0 | 0 of 1343 | 0.00067 | 0.00048 | 0 | pass |
| m | fp16 | `trt-rtx` | 78 | 1 | 1 | 31 of 1326 | 0.00126 | 0.00154 | 0 | pass |
| l | fp32 | `cuda` | 82 | 0 | 0 | 0 of 1394 | 0.00030 | 0.00014 | 0 | pass |
| l | fp32 | `trt-rtx` | 82 | 0 | 0 | 1 of 1394 | 0.00049 | 0.00029 | 0 | pass |
| l | fp32 | `directml` | 82 | 0 | 0 | 0 of 1394 | 0.00000 | 0.00000 | 0 | pass |
| l | fp16 | `cuda` | 82 | 0 | 0 | 13 of 1394 | 0.00073 | 0.00141 | 0 | pass |
| l | fp16 | `trt-rtx` | 82 | 0 | 1 | 28 of 1394 | 0.00139 | 0.00199 | 0 | pass |
| xl | fp32 | `cuda` | 77 | 1 | 1 | 0 of 1309 | 0.00030 | 0.00014 | 0 | pass |
| xl | fp32 | `trt-rtx` | 77 | 1 | 1 | 0 of 1309 | 0.00044 | 0.00030 | 0 | pass |
| xl | fp32 | `directml` | 77 | 0 | 0 | 0 of 1309 | 0.00000 | 0.00000 | 0 | pass |
| xl | fp16 | `cuda` | 77 | 1 | 1 | 6 of 1309 | 0.00078 | 0.00075 | 0 | pass |
| xl | fp16 | `trt-rtx` | 78 | 0 | 0 | 21 of 1326 | 0.00179 | 0.00176 | 0 | pass |

## Proposals and reference files

**Proposals.** none

**Reference implementations.** The host is the skellytracker package, so the list of step 7 is empty.

## Final verdict

| Item | Value |
|---|---|
| Verdict | describes |
| Batch conversion | converts |
| Reason | Each row is `exact`, `out of scope` or an accepted near-miss, and the gate passes for each file. |
| Missing evidence and runs | The EP `coreml`. |
| Accepted near-misses | D6, against the upstream library: [`decisions/entries/D3TV-convert-step-and-output-rows.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/D3TV-convert-step-and-output-rows.md) The score of the row is the class score of LibreYOLO. LibreYOLO reports the joined score, `class ** (1 - w) * quality ** w` ([`postprocess/libreyolo26.py:89-91`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L89-L91)). It keeps its candidates by the class score ([`postprocess/libreyolo26.py:57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L57)) and gives it to the NMS ([`postprocess/libreyolo26.py:62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L62)). Measured with [`libreyolo_exporter/parity/gate.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gate.py) and [`libreyolo_exporter/parity/reference.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/reference.py), over all images: the mean difference of the two scores is 0.099 to 0.121 for the five sizes, and the largest is 0.360. No detection is missing or extra. D11 and D12, against the upstream library: [`decisions/entries/63WC-accepted-differences-of-the-box-positions.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/63WC-accepted-differences-of-the-box-positions.md) |
| `out of scope` rows to tell the user | X1 |
| Spec defects that you found and did not propose | The inverse of the letterbox with one unrounded scale: it is in the list of the spec already. |
| Notes and questions to the maintainer | none |
