# Model intake: libreyolo26

The template is `model-sidecars/templates/model-intake.md` of skellyspecs at the commit in the header. Each link to the upstream code goes to the commit of the release 1.10.0.

**Status: final.** The verdict is `describes`. The gate on the reference files passes for each file.

## Inputs before you start

| Input | Path, URL or command | Status |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6. The `dynamic` export, if you plan to publish it. "Publishing" in `model-sidecars/model-addition-workflow/validation-and-publishing.md` gives the exceptions | `exports/detectors/object_detectors/libreyolo26/` (batch 3) and `exports/verification/libreyolo26/` (batches 1, 2 and 6). The files are not in git. | found |
| Input B of the batch-conversion check: `batch/inputs.yaml` with the script that writes `<size>.npy` for each size, with 6 different preprocessed images, and the SHA-256 of each file. The bundle does not hold the files. "Publishing" in `model-sidecars/model-addition-workflow/validation-and-publishing.md` tells when the check does not run | `batch/inputs.yaml` of this bundle; [`libreyolo_exporter/parity/batch_inputs.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/batch_inputs.py) | found |
| The upstream inference config (the test pipeline, not the training pipeline) | [`models/base/model.py:1668-1672`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/base/model.py#L1668-L1672) | found |
| The upstream preprocessing code | [`preprocess/libreyolo26.py:1-56`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L1-L56) | found |
| The upstream postprocessing code | [`postprocess/libreyolo26.py:32-86`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L32-L86) | found |
| One reference output of the upstream library on a known image | [`libreyolo_exporter/parity/upstream.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/upstream.py) writes it. It is not in this bundle. | found |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | rows LC1 to LC6 | found |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `libreyolo26` |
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
| `verification/libreyolo26/libreyolo26-n_b1_fp32.onnx` | n | 1 | fp32 | verification-only | `d4459d770220aee5b75dc65c1d2c4b753ad97c1d1b832031ba668e7397165fc5` |
| `verification/libreyolo26/libreyolo26-n_b2_fp32.onnx` | n | 2 | fp32 | verification-only | `e14078fe285b4455e6ca4a9730be226981e4099ecf7bfd6f87b0ddcd945e8195` |
| `detectors/object_detectors/libreyolo26/libreyolo26-n_b3_fp32.onnx` | n | 3 | fp32 | published | `81a55f9d92723685665d96c4d3eedc6021277b3c4892f45eb648030a06cb4906` |
| `verification/libreyolo26/libreyolo26-n_b6_fp32.onnx` | n | 6 | fp32 | verification-only | `e06c71eaeecdf622f3aa52275b7599e7de6156f30cf00f8261e9a2fd08a25565` |
| `verification/libreyolo26/libreyolo26-n_b1_fp16.onnx` | n | 1 | fp16 | verification-only | `6bcde383900b15fcdf572ce38e5c29e57d7568cead45b539c1d9a29f818a5238` |
| `verification/libreyolo26/libreyolo26-n_b2_fp16.onnx` | n | 2 | fp16 | verification-only | `b02a546a29a95f3309ae22a8f58f2b2f4f37f12bba9db327413bc94e8ec65d45` |
| `detectors/object_detectors/libreyolo26/libreyolo26-n_b3_fp16.onnx` | n | 3 | fp16 | published | `1e350be459e65d76510beab7f09348cacf48378658b4e1ccd89e5058a2cf099a` |
| `verification/libreyolo26/libreyolo26-n_b6_fp16.onnx` | n | 6 | fp16 | verification-only | `5efb4b7b64c85b44087043d8ea4f628ae8796d96832e814bc64f0aab1023d465` |
| `verification/libreyolo26/libreyolo26-s_b1_fp32.onnx` | s | 1 | fp32 | verification-only | `74edd73b6841774c8ebd9bbb0deaceae34189bb236bf8cc8f7617006cc1dbfa2` |
| `verification/libreyolo26/libreyolo26-s_b2_fp32.onnx` | s | 2 | fp32 | verification-only | `68916644a1c14c261bc50cecac19871c578d17aceb9995f72c582eb5b128b9f4` |
| `detectors/object_detectors/libreyolo26/libreyolo26-s_b3_fp32.onnx` | s | 3 | fp32 | published | `0c6b73ebaa845757330c2d39c759dc73e4b54921a1538ea2aacb1aeb09c5664a` |
| `verification/libreyolo26/libreyolo26-s_b6_fp32.onnx` | s | 6 | fp32 | verification-only | `37b27264a92266d168d01ae8d882ca1fb570b7949daf7499568e53ba6462677a` |
| `verification/libreyolo26/libreyolo26-s_b1_fp16.onnx` | s | 1 | fp16 | verification-only | `bc40d3c12107af15dd6ed4720fabeabd56f6262eebcb0b87fa7186f67dc8353f` |
| `verification/libreyolo26/libreyolo26-s_b2_fp16.onnx` | s | 2 | fp16 | verification-only | `49f65ae98fc85a36c047368ac1a8f4eef9d7a5b1c9995e4f946b321099d4de32` |
| `detectors/object_detectors/libreyolo26/libreyolo26-s_b3_fp16.onnx` | s | 3 | fp16 | published | `cc921697d88d716624fbe6fdd1b5ad8034f8950fe1c2a05552022ee732172f75` |
| `verification/libreyolo26/libreyolo26-s_b6_fp16.onnx` | s | 6 | fp16 | verification-only | `919a34b5845cb391bd88c2f357db289e512bfcf9ff85d35d2035409864860b03` |
| `verification/libreyolo26/libreyolo26-m_b1_fp32.onnx` | m | 1 | fp32 | verification-only | `f64fe1f862ec93b24f0915b276761458b13d6af44566a4673ea8ddbb9e0f13e0` |
| `verification/libreyolo26/libreyolo26-m_b2_fp32.onnx` | m | 2 | fp32 | verification-only | `1f3703658a9f9eae4a64102e92fbdb03a07192ffd0dd5039818f09c495daa997` |
| `detectors/object_detectors/libreyolo26/libreyolo26-m_b3_fp32.onnx` | m | 3 | fp32 | published | `f10ea554566ffa98838c808e7981219a6e19bb20557a01758b6628f18b8065e8` |
| `verification/libreyolo26/libreyolo26-m_b6_fp32.onnx` | m | 6 | fp32 | verification-only | `c581335675d303c7b1480a3d6532e5ebce272543b7c5ece7974198ff91081e64` |
| `verification/libreyolo26/libreyolo26-m_b1_fp16.onnx` | m | 1 | fp16 | verification-only | `064bc4a1abbd3c56386206035fdf0ad24c687194cedf40690b4e4533398c994c` |
| `verification/libreyolo26/libreyolo26-m_b2_fp16.onnx` | m | 2 | fp16 | verification-only | `31b160a81544a2db9a7d77f0851d98b4145c24fdbaf10014861aee735ce42924` |
| `detectors/object_detectors/libreyolo26/libreyolo26-m_b3_fp16.onnx` | m | 3 | fp16 | published | `37e69ef3564807018516ba05b205d6a3d17fa89036b4124c15b9d1187bca553c` |
| `verification/libreyolo26/libreyolo26-m_b6_fp16.onnx` | m | 6 | fp16 | verification-only | `9792a51f265813e562e7282b1f2e000312486b8d3f425e77cd48c1a4facc97e1` |
| `verification/libreyolo26/libreyolo26-l_b1_fp32.onnx` | l | 1 | fp32 | verification-only | `a19978f3bc5f54e2b834d44d57751f2b6215fb73a1cc07d43116270e21f250e5` |
| `verification/libreyolo26/libreyolo26-l_b2_fp32.onnx` | l | 2 | fp32 | verification-only | `296df01074c22c4eed1e250510f7bb6d90aa785950fb05d4e5c9682ce17f5818` |
| `detectors/object_detectors/libreyolo26/libreyolo26-l_b3_fp32.onnx` | l | 3 | fp32 | published | `78324fb339717c7e83a06a8ca1b3d4a0b718e47b189de86f01f984718a56b364` |
| `verification/libreyolo26/libreyolo26-l_b6_fp32.onnx` | l | 6 | fp32 | verification-only | `7ce9287cac885b5f97b52d56faaaab25a49d492cd81694df2b67c40c69c0c2d3` |
| `verification/libreyolo26/libreyolo26-l_b1_fp16.onnx` | l | 1 | fp16 | verification-only | `7f33726563c6d1f5b1b083645ff331582447f19922bdaa69e14d43f379035290` |
| `verification/libreyolo26/libreyolo26-l_b2_fp16.onnx` | l | 2 | fp16 | verification-only | `1082414460da4ca9ae37729e1aac9096396ec6b2996aab4f714862ee8540cf84` |
| `detectors/object_detectors/libreyolo26/libreyolo26-l_b3_fp16.onnx` | l | 3 | fp16 | published | `1c30d9c93e81aae6d235be51cbcda70dd82ce1cff06d48cd1879d1f3e168d029` |
| `verification/libreyolo26/libreyolo26-l_b6_fp16.onnx` | l | 6 | fp16 | verification-only | `17d979e7a7cbe8970c71d8b64cf0f889edf747b8e4900882170fafa3bfb2894b` |
| `verification/libreyolo26/libreyolo26-xl_b1_fp32.onnx` | xl | 1 | fp32 | verification-only | `d049537678ad0b113f73f3bfadd467f7b201c9067e9f4d1a6d1492b9f8b45b24` |
| `verification/libreyolo26/libreyolo26-xl_b2_fp32.onnx` | xl | 2 | fp32 | verification-only | `2e886cddb216bcd277e6c6a5c451419a6f1a1b48ca6623fb0c0e777ee8878439` |
| `detectors/object_detectors/libreyolo26/libreyolo26-xl_b3_fp32.onnx` | xl | 3 | fp32 | published | `7fdb867902a1e570475e49f1cf21bc12f8eb937fff54cc04d3185f57d95e4ebe` |
| `verification/libreyolo26/libreyolo26-xl_b6_fp32.onnx` | xl | 6 | fp32 | verification-only | `66d0364ac5466561461ef028017021674c8e7acd609e669b0c08da9e1bda4057` |
| `verification/libreyolo26/libreyolo26-xl_b1_fp16.onnx` | xl | 1 | fp16 | verification-only | `832ca1e717a83f78da6aabb4aadfaacf843588c3bcec51c65d3a25f3340a7ef5` |
| `verification/libreyolo26/libreyolo26-xl_b2_fp16.onnx` | xl | 2 | fp16 | verification-only | `138525db2a507db08a0f40817589b6208d7047593fa625c41f5cae7a4fcb34b7` |
| `detectors/object_detectors/libreyolo26/libreyolo26-xl_b3_fp16.onnx` | xl | 3 | fp16 | published | `ac5147b07b57125dc5a36c2fe26928592a3f2369e39398318435fd7658a88f7b` |
| `verification/libreyolo26/libreyolo26-xl_b6_fp16.onnx` | xl | 6 | fp16 | verification-only | `fc148b68198e6f584c3a7175988d26b21777791ad15ed8d6635a8d6e4ffa21fb` |

## Property table

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | graph read with onnx 1.22.0 | `common.input` | `images` | exact | — |
| G2 | Input dtype | graph read with onnx 1.22.0: FLOAT in all 40 files | `common.input` | `fp32: float32`, `fp16: float32` | exact | — |
| G3 | Input layout | graph read with onnx 1.22.0: [B, 3, 640, 640]; [`preprocess/libreyolo26.py:48-50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L48-L50) | `common.input` | `not used` | exact | — |
| G4 | Input dims (batch, channels, height, width) for each size | graph read with onnx 1.22.0: [B, 3, 640, 640] for each size | `common.sizes_and_artifacts`, `common.input` | `shape: [-1, 3, 640, 640]` | exact | — |
| G5 | Output: name, dtype and shape | graph read with onnx 1.22.0: FLOAT, [B, 8400, 6] for each size; [`libreyolo_exporter/export/network.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/network.py) | `common.outputs` | `detections`, `output_shapes: [[3, 8400, 6]]` | exact | The exporter joins the outputs of `ExportWrapper` ([`models/libreyolo26/nn.py:623-656`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L623-L656)) in one output ([`decisions/entries/D3TV-convert-step-and-output-rows.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/D3TV-convert-step-and-output-rows.md), item 2). |
| G6 | Batch of each file: a static `N`, or dynamic | graph read with onnx 1.22.0: static 1, 2, 3 and 6 | `common.batching` (`batching.batch`), `common.sizes_and_artifacts` (Batch forms) | `batch: 3` | exact | — |
| G6a | Batch axis: dim 0 of each input and each output | graph read with onnx 1.22.0: dim 0 of `images` and of `detections` | `common.batching` | `not used` | exact | — |
| G6b | Batch conversion: the verdict of the batch-conversion check | The tool `batch`: the verdict `converts` ([`payloads/libreyolo26/batch/report.json`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/payloads/libreyolo26/batch/report.json)) | `common.batch_conversion` | `batch_conversion: {profile_id: static-batch-v1}` | exact | — |
| G7 | I/O dtype for each precision: the input and every output | graph read with onnx 1.22.0: FLOAT for the input and the output of each precision | `common.input`, `common.outputs` | float32 for each | exact | — |
| G8 | Normalization inside the graph (Sub, Div or Mul near the input) | [`preprocess/libreyolo26.py:50`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/preprocess/libreyolo26.py#L50): the division by 255 is not in the graph | `pre.normalize` | `unit_float` on the host | exact | — |
| G9 | NMS or TopK inside the graph (near the outputs) | graph read with onnx 1.22.0: no NonMaxSuppression; TopK 1 in 40 files | `post.object.decode` (Selection behaviour) | `selection: nms` | exact | — |
| G9a | Parameters of the NMS inside the graph: IoU threshold, score threshold and row caps, compared with the upstream test config | The graph gives each cell. It has no IoU threshold and no score threshold. | `post.object.selection.none` | `not used` | exact | — |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | [`libreyolo_exporter/families/libreyolo26_detect/__init__.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/families/libreyolo26_detect/__init__.py) | `common.identity` | `libreyolo26` | exact | — |
| F2 | `role`: `object_detector`, `keypoint_detector`, or both | [`postprocess/libreyolo26.py:71-84`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L71-L84) | `common.identity` | `[object_detector]` | exact | — |
| F3 | Sizes, and what differs between them | The checkpoint names of the upstream pages on Hugging Face; [`libreyolo_exporter/families/libreyolo26_detect/__init__.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/families/libreyolo26_detect/__init__.py) | `common.sizes_and_artifacts` | `n`, `s`, `m`, `l`, `xl` | exact | — |
| F4 | One contract for all sizes: channel order, normalization, resize method, output semantics, selection mode, NMS parameters, classes | One pre- and postprocessing for each size ([`postprocess/libreyolo26.py:32`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L32)) | `common.sizes_and_artifacts` (family invariant) | one top level | exact | — |
| F5 | ONNX file names: `{model_id}-{size}_b{batch}_{precision}.onnx`, where `{batch}` is `batching.batch`, or `{model_id}-{size}_{precision}.onnx` for the batch `dynamic` | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.file_layout` | `libreyolo26-{size}_b3_{precision}.onnx` | exact | — |
| F6 | `display_name` (required) | [`libreyolo_exporter/families/libreyolo26_detect/__init__.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/families/libreyolo26_detect/__init__.py) | `common.identity` | `LibreYOLO26` | exact | — |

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
| D2 | Fields of a detection row | [`libreyolo_exporter/export/network.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/network.py); [`models/libreyolo26/nn.py:359-360`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L359-L360): xyxy | `post.object.outputs`, `post.object.decode` | `fields: [x1, y1, x2, y2, score, class_index]`, `box_format: xyxy` | exact | — |
| D3 | Box space: model-input pixels or normalized | [`models/libreyolo26/nn.py:366-369`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L366-L369): the boxes are in pixels of the input | `post.object.decode`, `post.unprojection` | `box_space: pixel` | exact | — |
| D4 | Selection: graph-final rows | [`postprocess/libreyolo26.py:62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L62) and [`postprocess/libreyolo26.py:94-100`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L94-L100): hard NMS for each class | `post.object.decode` (`selection`), `post.object.selection.nms` | `selection: nms` | exact | — |
| D5 | Score activation: sigmoid inside the graph or on the host | [`models/libreyolo26/nn.py:360`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/nn.py#L360): in the graph | `post.object.decode`, `post.object.selection.top_k` (`score_activation`) | `not used` | exact | — |
| D6 | Score source and class source | [`libreyolo_exporter/export/network.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/network.py): the best class of each cell. The upstream can give one cell in two classes ([`postprocess/libreyolo26.py:57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L57)) | `post.object.decode`, `post.object.selection.top_k` (`class_logits_output`) | `score_field: score`, `class_field: class_index` | near-miss | Accepted by the user for this model: [`decisions/entries/D3TV-convert-step-and-output-rows.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/D3TV-convert-step-and-output-rows.md), item 4. Measured with [`libreyolo_exporter/parity/gate.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gate.py) and [`libreyolo_exporter/parity/reference.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/reference.py). Rows of one side only, by size: s: `coco_000000064084`, class `fork`, box [135.94, 62.47, 272.45, 240.9] in pixels of the picture, score 0.2503, only in LibreYOLO, step: one class for each cell; l: `crop_bottom`, class `spoon`, box [130.4, 64.14, 274.52, 242.46] in pixels of the picture, score 0.3406, only in LibreYOLO, step: one class for each cell; xl: `crop_bottom`, class `spoon`, box [132.4, 63.66, 273.09, 243.1] in pixels of the picture, score 0.2774, only in LibreYOLO, step: one class for each cell. Each one is a second class of a cell. The sizes n and m have none. In the size xl, the same step also changes one score by 0.026: for a spoon in `coco_000000064084`, the best cell of LibreYOLO has another best class, so the NMS keeps the next cell. |
| D7 | Thresholds from the upstream test config: NMS IoU, NMS score and the box-size filter (mmdet `min_bbox_size`), final confidence | [`models/base/model.py:1668-1669`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/base/model.py#L1668-L1669): confidence 0.25, IoU 0.45. No size filter exists. | `post.object.selection.nms` (`nms`), `post.object.decode` (`min_box_size`, `min_score`) | `min_score: 0.25`, `iou_threshold: 0.45`, `score_threshold: 0.01` | exact | `score_threshold` is a choice of the exporter, so that a caller can use a lower limit. Hard NMS gives the same rows above each limit. `val` of the upstream uses the IoU 0.7 ([`postprocess/libreyolo26.py:26`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L26)) and the confidence 0.001: the published scores are with these values. |
| D8 | Threshold comparison | [`postprocess/libreyolo26.py:57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L57): `>` on float32 scores | `post.object.decode` (Selection behaviour) | strict `>` of the spec | exact | — |
| D9 | Row limits: graph-final row count | [`postprocess/libreyolo26.py:41`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L41) and [`postprocess/libreyolo26.py:62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L62): 300 rows after the NMS | `post.object.selection.none`, `post.object.selection.top_k`, `post.object.selection.nms` | `post_nms_top_k: 300` | exact | The upstream also has a limit of 10 000 candidates before the NMS. The graph gives 8400 rows, so it cannot be reached. |
| D10 | Classes: `object.classes` (the class names in model index order) and `object.decode.keep_classes` (the classes that the host keeps) | the metadata of each checkpoint: 80 names, index 0 is `person` | `post.object.decode` | 80 names, no `keep_classes` | exact | — |
| D11 | Unprojection of boxes and keypoints to the source image (the inverse of the resize method) | [`postprocess/libreyolo26.py:53-54`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L53-L54): subtract the pad, then divide each axis by the one unrounded ratio | `post.unprojection`, `pre.resize.letterbox` (Inverse), `post.keypoint.decode.simcc`, `post.keypoint.decode.coordinate` | `not used` | near-miss | The spec divides each axis by its own scale, from the rounded size. Accepted by the user in ADR-63WC, item 1 ([`decisions/entries/63WC-accepted-differences-of-the-box-positions.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/63WC-accepted-differences-of-the-box-positions.md)). Measured on 19 pictures with [`libreyolo_exporter/parity/unprojection.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/unprojection.py): pictures that reach it: 4 (n), 4 (s), 4 (m), 4 (l), 4 (xl). The largest difference is 0.498 model-input px. With the scale of the spec on the two sides it is 0.00223 px. The same inverse is in the list "Spec defects" of `model-sidecars/decisions/open-work.md`. |
| D12 | Box clamp to the source image | [`postprocess/libreyolo26.py:113-116`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L113-L116): x to [0, W], y to [0, H] | `post.object.decode` | `clamp_boxes: true`, `min_box_size: 0` | near-miss | The upstream drops a box with no area before the NMS ([`postprocess/libreyolo26.py:55-57`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L55-L57)). The host does it after the NMS. Accepted by the user in ADR-63WC, item 2 ([`decisions/entries/63WC-accepted-differences-of-the-box-positions.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/63WC-accepted-differences-of-the-box-positions.md)). No picture of the set reaches it: no detection is missing and none is extra. On a constructed input ([`decisions/scripts/63wc_box_in_the_padding.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/scripts/63wc_box_in_the_padding.py)), a false box in the padding suppresses a real box with the IoU 0.65. |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | the model has no keypoint output | `post.keypoint.schema` | `not used` | exact | — |
| K2 | `point_names` in native output order | the model has no keypoint output | `post.keypoint.schema` (`keypoint.point_names`) | `not used` | exact | — |
| K3 | Skeletons: named skeletons and their edges | the model has no keypoint output | `post.keypoint.schema` (`keypoint.skeletons`) | `not used` | exact | — |
| K4 | Output geometry | the model has no keypoint output | `post.keypoint.schema` (`keypoint.geometry`, `keypoint.decode`), `post.keypoint.decode.simcc`, `post.keypoint.decode.coordinate` | `not used` | exact | — |
| K5 | Keypoint axis and keypoint count of each pose output | the model has no keypoint output | `post.keypoint.schema` (`keypoint_axis`, `keypoint_count`) | `not used` | exact | — |
| K6 | Bottom-up row alignment: pose row `q` belongs to detection row `q` | the model has no keypoint output | `post.keypoint.bottom_up` | `not used` | exact | — |
| K7 | Keypoints packed into the detection row | the model has no keypoint output | `post.keypoint.bottom_up` | `not used` | exact | — |
| K8 | Keypoint score: its source, and its activation | the model has no keypoint output | `post.keypoint.decode.simcc`, `post.keypoint.decode.coordinate`, `post.keypoint.bottom_up`, `post.keypoint.schema` (Decoded keypoints) | `not used` | exact | — |
| K10 | Overlay (optional) | the model has no keypoint output | `post.keypoint.overlay` | `not used` | exact | — |
| K11 | Landmark schema | the model has no keypoint output | `post.keypoint.schema` (`keypoint.landmark_schema`), `post.keypoint.landmark_schema`, `post.keypoint.canonical_mapping` | `not used` | exact | — |
| K12 | Score map of a `simcc` model | the model has no keypoint output | `post.keypoint.score_map` | `not used` | exact | — |
| K13 | Keypoint clamp to the source image | the model has no keypoint output | `post.keypoint.schema` | `not used` | exact | — |
| K14 | Crop score of a top-down model | the model has no keypoint output | `post.keypoint.schema` | `not used` | exact | — |
| K15 | Binary class of a top-down model | the model has no keypoint output | `post.keypoint.schema` | `not used` | exact | — |
| K16 | Depth `z` of a `3d` model | the model has no keypoint output | `post.keypoint.schema` | `not used` | exact | — |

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
| L1 | Sidecar path: `<export root>/detectors/object_detectors/{family}/{model_id}.yaml` for the `role` `[object_detector]`, where `{family}` is the `model_id`; or `<export root>/detectors/keypoint_detectors/{family}/{group}/{model_id}.yaml` for a `role` with `keypoint_detector`, also with both roles | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) | `format.file_layout` (Storage layout) | `exports/detectors/object_detectors/libreyolo26/libreyolo26.yaml` | exact | — |
| L2 | The ONNX files are in the same folder as the sidecar | [`libreyolo_exporter/export/finalize.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/export/finalize.py) | `format.file_layout` (File pairing rules) | same folder | exact | — |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Rectangular canvas of `predict` | [`models/libreyolo26/model.py:178-189`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/models/libreyolo26/model.py#L178-L189): `predict` makes a rectangle and not a square | `pre.resize.letterbox` | `not used` | out of scope | A choice of the caller. The static export has a square input, as `val` and the export of the upstream have. |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file | [`exports/detectors/object_detectors/libreyolo26/libreyolo26.yaml`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/exports/detectors/object_detectors/libreyolo26/libreyolo26.yaml) |
| Exporter code that writes it | `write_sidecar` of [`libreyolo_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/writer.py) and `build_sidecar` of [`libreyolo_exporter/sidecar/build.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/sidecar/build.py) |
| Is the file tracked in git? | yes |
| Export command | `uv run python -m libreyolo_exporter.sidecar.writer --family libreyolo26_detect --root exports` |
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
| Pose | not used | not used | the model has no keypoint output |
| Overlay | not used | not used | the sidecar has no overlay |

**Checks of the exporter.**

| Check | Script or command | Result |
|---|---|---|
| Unit tests | `uv run pytest` | pass |

## Parity proof

The ONNX host is the skellytracker package. The exporter has no host implementation, so this bundle has no `vector-runs.yaml`.

**Parity result.** The gate and the comparison with the original ran on 19 pictures ([`libreyolo_exporter/parity/gate.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gate.py) and [`libreyolo_exporter/parity/reference.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/reference.py)), on the CPU EP at batch 3 with 3 threads on the two sides. The reference has each accepted difference. Positions are in pixels of the model input. For an fp32 file, the column "95 % point" has the value of `final_limit`, because its limit is for each value. The reference files are in `parity/`. This run used skellytracker 92e6a912b92791816b3ad8866fca8845c273f91f, the version that the exporter pins.

| File | box: 95 % point, largest | score: 95 % point, largest | One side only | Clear difference, all pictures: score means, detections, keypoints | Result |
|---|---|---|---|---|---|
| n fp32 | 0.001463, 0.001463 | 0.000006, 0.000006 | 0 | 0.0000; 0 of 140; 0 of 0 | pass |
| n fp16 | 0.921509, 2.362976 | 0.008994, 0.014488 | 3 | 0.0027; 3 of 140; 0 of 0 | pass |
| s fp32 | 0.002228, 0.002228 | 0.000018, 0.000018 | 0 | 0.0000; 1 of 142; 0 of 0 | pass |
| s fp16 | 0.136749, 1.072784 | 0.003726, 0.015064 | 0 | 0.0015; 1 of 142; 0 of 0 | pass |
| m fp32 | 0.000287, 0.000287 | 0.000015, 0.000015 | 0 | 0.0000; 0 of 148; 0 of 0 | pass |
| m fp16 | 0.196655, 1.329498 | 0.009756, 0.042601 | 0 | 0.0025; 0 of 148; 0 of 0 | pass |
| l fp32 | 0.000916, 0.000916 | 0.000007, 0.000007 | 0 | 0.0000; 1 of 160; 0 of 0 | pass |
| l fp16 | 0.111755, 0.362206 | 0.003005, 0.008264 | 1 | 0.0009; 2 of 160; 0 of 0 | pass |
| xl fp32 | 0.000183, 0.000183 | 0.000006, 0.000006 | 0 | 0.0002; 1 of 167; 0 of 0 | pass |
| xl fp16 | 0.112213, 1.448639 | 0.003851, 0.009180 | 0 | 0.0011; 1 of 167; 0 of 0 | pass |

An earlier run compares the files with the detections of LibreYOLO with no accepted scale.

| Size | Precision | Score limit | Detections | Missing | Extra | Largest px before NMS | Largest score difference before NMS | Largest px after NMS |
|---|---|---|---|---|---|---|---|---|
| n | fp32 | 0.25 | 140 | 0 | 0 | 0.4983 | 0.065235 | 0.4983 |
| n | fp16 | 0.25 | 140 | 3 | 0 | 2.3630 | 0.065562 | 2.3630 |
| s | fp32 | 0.25 | 141 | 0 | 0 | 0.4897 | 0.069130 | 0.4978 |
| s | fp16 | 0.25 | 141 | 0 | 0 | 1.0728 | 0.066304 | 1.0728 |
| m | fp32 | 0.25 | 148 | 0 | 0 | 0.4979 | 0.392182 | 0.4979 |
| m | fp16 | 0.25 | 148 | 0 | 0 | 0.5161 | 0.371165 | 1.5541 |
| l | fp32 | 0.25 | 159 | 0 | 0 | 0.4958 | 0.212070 | 0.4958 |
| l | fp16 | 0.25 | 159 | 1 | 0 | 0.5263 | 0.211446 | 0.5263 |
| xl | fp32 | 0.25 | 166 | 0 | 0 | 0.4893 | 0.263088 | 0.4983 |
| xl | fp16 | 0.25 | 166 | 0 | 0 | 0.5450 | 0.259973 | 1.4486 |
| n | fp32 | 0.05 | 325 | 0 | 0 | 0.4983 | 0.065235 | 0.4983 |
| n | fp16 | 0.05 | 325 | 4 | 2 | 339.7929 | 0.090531 | 3.1582 |
| s | fp32 | 0.05 | 295 | 0 | 0 | 0.4947 | 0.069130 | 0.4978 |
| s | fp16 | 0.05 | 295 | 3 | 2 | inf | inf | 1.6344 |
| m | fp32 | 0.05 | 323 | 0 | 0 | 0.4979 | 0.392182 | 0.4979 |
| m | fp16 | 0.05 | 323 | 1 | 2 | 4.0964 | 0.371165 | 4.2913 |
| l | fp32 | 0.05 | 305 | 0 | 0 | 0.4958 | 0.212070 | 0.4958 |
| l | fp16 | 0.05 | 305 | 0 | 0 | 4.8393 | 0.211446 | 5.4419 |
| xl | fp32 | 0.05 | 283 | 0 | 0 | 0.4893 | 0.263088 | 0.4983 |
| xl | fp16 | 0.05 | 283 | 0 | 0 | 0.7206 | 0.259973 | 1.4486 |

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
| Keypoints and keypoint scores | not used |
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
| Overflow test of each fp16 file | n: 1844; s: 734; m: 712; l: 745; xl: 714. The limit is 32752. Each file passes. |

| Size | Precision | EP | Pairs | One-side detections | Detections that fail | Mean of the row score | Lost inputs | Result |
|---|---|---|---|---|---|---|---|---|
| n | fp32 | `cuda` | 140 | 0 | 0 | 0.00094 | 0 | pass |
| n | fp32 | `trt-rtx` | 140 | 1 | 1 | 0.00195 | 0 | pass |
| n | fp32 | `directml` | 140 | 0 | 0 | 0.00000 | 0 | pass |
| n | fp16 | `cuda` | 137 | 3 | 3 | 0.00229 | 0 | pass |
| n | fp16 | `trt-rtx` | 137 | 4 | 4 | 0.00307 | 0 | pass |
| s | fp32 | `cuda` | 141 | 0 | 0 | 0.00058 | 0 | pass |
| s | fp32 | `trt-rtx` | 141 | 0 | 0 | 0.00132 | 0 | pass |
| s | fp32 | `directml` | 141 | 0 | 0 | 0.00000 | 0 | pass |
| s | fp16 | `cuda` | 141 | 0 | 1 | 0.00160 | 0 | pass |
| s | fp16 | `trt-rtx` | 141 | 0 | 1 | 0.00362 | 0 | pass |
| m | fp32 | `cuda` | 148 | 0 | 0 | 0.00077 | 0 | pass |
| m | fp32 | `trt-rtx` | 148 | 0 | 0 | 0.00198 | 0 | pass |
| m | fp32 | `directml` | 148 | 0 | 0 | 0.00000 | 0 | pass |
| m | fp16 | `cuda` | 148 | 0 | 0 | 0.00260 | 0 | pass |
| m | fp16 | `trt-rtx` | 147 | 1 | 2 | 0.00561 | 0 | pass |
| l | fp32 | `cuda` | 159 | 0 | 0 | 0.00042 | 0 | pass |
| l | fp32 | `trt-rtx` | 159 | 0 | 0 | 0.00093 | 0 | pass |
| l | fp32 | `directml` | 159 | 0 | 0 | 0.00000 | 0 | pass |
| l | fp16 | `cuda` | 158 | 1 | 1 | 0.00133 | 0 | pass |
| l | fp16 | `trt-rtx` | 158 | 1 | 1 | 0.00302 | 0 | pass |
| xl | fp32 | `cuda` | 166 | 0 | 0 | 0.00041 | 0 | pass |
| xl | fp32 | `trt-rtx` | 166 | 0 | 0 | 0.00074 | 0 | pass |
| xl | fp32 | `directml` | 166 | 0 | 0 | 0.00000 | 0 | pass |
| xl | fp16 | `cuda` | 165 | 1 | 1 | 0.00149 | 0 | pass |
| xl | fp16 | `trt-rtx` | 166 | 0 | 0 | 0.00194 | 0 | pass |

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
| Accepted near-misses | D6, against the upstream library: [`decisions/entries/D3TV-convert-step-and-output-rows.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/D3TV-convert-step-and-output-rows.md) Measured with [`libreyolo_exporter/parity/gate.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/gate.py) and [`libreyolo_exporter/parity/reference.py`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/libreyolo_exporter/parity/reference.py). Rows of one side only, by size: s: `coco_000000064084`, class `fork`, box [135.94, 62.47, 272.45, 240.9] in pixels of the picture, score 0.2503, only in LibreYOLO, step: one class for each cell; l: `crop_bottom`, class `spoon`, box [130.4, 64.14, 274.52, 242.46] in pixels of the picture, score 0.3406, only in LibreYOLO, step: one class for each cell; xl: `crop_bottom`, class `spoon`, box [132.4, 63.66, 273.09, 243.1] in pixels of the picture, score 0.2774, only in LibreYOLO, step: one class for each cell. Each one is a second class of a cell. The sizes n and m have none. In the size xl, the same step also changes one score by 0.026: for a spoon in `coco_000000064084`, the best cell of LibreYOLO has another best class, so the NMS keeps the next cell. D11 and D12, against the upstream library: [`decisions/entries/63WC-accepted-differences-of-the-box-positions.md`](https://github.com/domisjustanumber/LibreYOLO-Exporter/blob/2ae95ff47abc8f98786a982db0d2b0d66027612b/decisions/entries/63WC-accepted-differences-of-the-box-positions.md) |
| `out of scope` rows to tell the user | X1 |
| Spec defects that you found and did not propose | The inverse of the letterbox with one unrounded scale: it is in the list of the spec already. |
| Notes and questions to the maintainer | none |
