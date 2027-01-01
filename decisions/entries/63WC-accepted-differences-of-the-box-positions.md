# 63WC — Two accepted differences from LibreYOLO, and the box in the padding

**Status:** accepted, 2027-01-01 (user: items 1 and 2; exporter: item 3).

## Decision

1. **Scale.** For `libreyolo26` (boxes) and `libreyolo26-coco17` (boxes and keypoints), this difference is accepted: LibreYOLO divides
   both axes by one unrounded scale, and skellytracker divides each axis by its own scale, from the rounded size.
2. **Order.** For the same two models, this difference is accepted: LibreYOLO drops a box that lies in the padding before its NMS,
   and skellytracker drops it after the NMS.
3. **Sidecar.** Each LibreYOLO sidecar has `min_box_size: 0`. Without it, skellytracker does not drop such a box: it gives a box with no
   height or no width at the edge of the picture.

The acceptance covers these two models and these two properties only. The rows D11 and D12 of the intakes stay `near-miss`.

The questions to the user gave these values. Scale: at most 0.5 pixels at the 640-pixel input, on 4 of 19 pictures. Order: no
detection was missing or extra in the 19 pictures, and a false box in the padding can push out a real box that it overlaps. The question was:
"Do you accept both differences for the LibreYOLO26 box and pose models?" The answer of the user, word for word: "Ok accept both".

When the user answered, the sidecars did not have item 3 yet. The question said that skellytracker drops the box after the NMS. Item 3
makes that true.

## Evidence

- LibreYOLO 1.10.0, [`postprocess/libreyolo26.py:53-62`](https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/libreyolo/postprocess/libreyolo26.py#L53-L62).
- Scale: [`unprojection.py`](../../libreyolo_exporter/parity/unprojection.py) on 19 pictures, each size, fp32 on the CPU. The largest
  difference is 0.499 pixels of the input. With one scale on the two sides, it is 0.003.
- Order: no picture of the 19 reaches it. [`63wc_box_in_the_padding.py`](../scripts/63wc_box_in_the_padding.py) is a constructed input with a
  false box in the padding (score 0.9) and a real box (score 0.8) with the IoU 0.65. LibreYOLO gives the real box, and
  skellytracker gives no box. With only the false box, both give no box.
- COCO val2017, 5000 pictures, without item 3: 276 boxes with no area in the results of the ten models, at the score 0.01. Four of
  them had a score of 0.25 or more. The highest was 0.39.

## Consequences

- skellyspecs ADR-Z8BV applies an accepted difference to the reference, and keeps the limits of the gate. With that,
  [`gate.py`](../../libreyolo_exporter/parity/gate.py) gives no fault of the two steps of this entry, for each of the 20 files (2027-01-01).
- The gate passes, so the verdict of the two intakes is `describes`. See [ADR-D3TV](D3TV-convert-step-and-output-rows.md), "The gate of skellyspecs".
