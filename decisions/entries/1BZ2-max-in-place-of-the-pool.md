# 1BZ2 — Maximum nodes in place of the 2 x 2 pool of the first block

**Status:** accepted, 2026-12-31 (user).

## Decision

1. In the first block of the sizes `s`, `m`, `l` and `xl`, `TwoByTwoMax` in
   [`network.py`](../../libreyolo_exporter/export/network.py) replaces `MaxPool2d(2, stride=1)`. It takes the maximum of
   each row and the next row, and then of each column and the next column. That is the same calculation. The plugin uses the
   same code, so the change is also in the model of a user. The size `n` has an other first block with no such pool.
2. `clean()` in [`graph.py`](../../libreyolo_exporter/export/graph.py) writes the shape of the output into the file. The
   exporter of torch gives no output shape for these four sizes, and the sidecar writer needs it.

## Reason

- `trt-rtx` gives wrong numbers for this pool. LibreYOLO pads one row and one column of zeros, at the bottom and at the
  right only, and then uses the pool. `trt-rtx` is the first choice of SkellyTracker on an RTX GPU, so the files were not
  usable there.
- The change is in the network before the export. So `compare.py` checks each new file against the network of LibreYOLO,
  which still has the pool.

## Evidence

Windows, RTX 3070, 2026-12-31, 19 pictures, each EP against the fp32 file on the CPU.

- Before the change, `cuda` and `directml` were right for each size, and `trt-rtx` was right only for the size `n`. The fp32
  file of `libreyolo26-s` had 148 detections on one side only and 34 pairs, and a mean score difference of 0.23. Each node was
  on `trt-rtx`, with no error and no warning.
- The network of `s`, cut after one node at a time: the two pads and the two convolutions after them were right (0.03 or less).
  The pool was wrong by 7.6, with a largest value of 8.3.
- After the change, `s` of both families was good on `trt-rtx` and on `cuda`, in fp32 and fp16: 141 of 141 and 73 of 73
  detections with no one-sided detection, and a mean score difference of 0.0032 or less.
- Then all sizes of both families were good on `trt-rtx`, in fp32 and fp16 (ADR-36K1).
- On the CPU the new fp32 files of `n` and `s` of both families give the same bits as the old files.

## Alternatives rejected

- Other forms of the same file for `s` on `trt-rtx`: constant pads, `ceil_mode` 0, and both together gave the same wrong
  numbers. A `Concat` with zeros in place of the pad was worse. A pad on each side with a `Slice` after it was right, but it
  has more nodes than the maximum and keeps the pool.
- Tell SkellyTracker not to use `trt-rtx` for these models: a model file holds no rule for an EP, and the GPU would be slower.

## Not repeated

- The count of the nodes of each EP does not find this fault. Compare the values of each size, not only of the smallest.
