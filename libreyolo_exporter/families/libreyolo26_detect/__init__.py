"""The LibreYOLO26 detect family: plain values for the export and the sidecar writer."""

MODEL_ID = "libreyolo26"
TASK = "detect"
# size: (checkpoint, its SHA-256). None: nobody has checked the file yet, and the export then refuses it.
CHECKPOINTS: dict[str, tuple[str, str | None]] = {size: (f"LibreYOLO26{size}.pt", None) for size in ("n", "s", "m", "l", "xl")}

DISPLAY_NAME = "LibreYOLO26"
SIDECAR_FOLDER = "detectors/object_detectors/libreyolo26"
LANDMARK_SCHEMA = None
POINTS: list[str] = []
SKELETONS: list[dict] = []
WEIGHTS_LICENSE = {
    "id": "Apache-2.0",
    "url": "https://github.com/LibreYOLO/libreyolo/blob/a25f88c84310e003c2478aee2ce642e952b5ed2c/weights/LICENSE_NOTICE.txt",
}
# The datasets that the license notice of LibreYOLO names. Each has its own terms, which are not the terms of the weights.
TRAINING_DATA = [
    {
        "name": "COCO 2017 (train2017)",
        "url": "https://cocodataset.org/",
        "use": "training",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-COCO-Images", "url": "https://cocodataset.org/#termsofuse"},
    },
    {
        "name": "Objects365",
        "url": "https://www.objects365.org/",
        "use": "pretraining",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-Objects365-Terms", "url": "https://www.objects365.org/download.html"},
    },
    {
        "name": "ImageNet-1K",
        "url": "https://www.image-net.org/",
        "use": "pretraining",
        "license": {"id": "LicenseRef-ImageNet-Terms", "url": "https://www.image-net.org/download.php"},
    },
]
