"""The LibreYOLO26 detect family: plain values for the export and the sidecar writer."""

MODEL_ID = "libreyolo26"
TASK = "detect"
# size: (checkpoint, its SHA-256). The pages on Hugging Face give the same values (2026-12-31).
CHECKPOINTS: dict[str, tuple[str, str | None]] = {
    "n": ("LibreYOLO26n.pt", "a522e29901d2fa6c80ef530dec8d301d37ffdcedd8f2262ef865f6e378ffe74c"),
    "s": ("LibreYOLO26s.pt", "183c9d093c42d5725284bcf75d58907667f4683f7c7097f1aceab0921425b09d"),
    "m": ("LibreYOLO26m.pt", "2f90603108f2a107098043fce4c2e9032c7547bb534378b99f745437fd05b843"),
    "l": ("LibreYOLO26l.pt", "1bfd049b9947578b5e287e13b73de62777c1cafcec2054dbe04ff8455b9e5af1"),
    "xl": ("LibreYOLO26xl.pt", "841a961c36c26427dcad35f646fe1625c0946a347e16b554121f51c7a5275d20"),
}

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
