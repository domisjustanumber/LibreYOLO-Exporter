# 9ADW — The files use opset 20

**Status:** accepted, 2026-12-31 (agent; the user did not decide it).

## Decision

Each ONNX file has opset 20, the newest opset that this exporter of torch writes. The constant is `OPSET` in
[`families/__init__.py`](../../libreyolo_exporter/families/__init__.py).

## Reason

- The model exporter guide says: start at the newest opset that the tool supports, and go down only when a node goes to the
  CPU EP. No node did.

## Evidence

- 2026-12-31, Windows, RTX 3070: the sizes `n` and `l` of both families at the opsets 18, 19 and 20, fp32 and fp16, batch 3,
  on `cuda` and on `trt-rtx`. In all 48 runs each node was on the GPU EP.
- The three opsets gave the same node types and the same number of each type for the fp16 file of `libreyolo26-n`.
- Time of one run of the fp16 file of size `n` on `trt-rtx`, the median of 600 runs, with the opsets in turns after a
  warm-up: 2.86, 2.87 and 2.84 ms (boxes), and 6.64 ms with each opset (keypoints).

## Not repeated

- A first timing gave 8 ms with the opsets 19 and 20 against 2.9 ms with 18. That was the warm-up of `trt-rtx`, not the opset.
- A node on the GPU is no proof of a correct result. In this trial all nodes of size `l` were on `trt-rtx`, and the
  results were wrong ([ADR-1BZ2](1BZ2-max-in-place-of-the-pool.md)).
