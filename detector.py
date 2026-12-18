"""
detector.py - YOLO11n person detection (+ ByteTrack via Ultralytics)

"""

import os
import tempfile

import yaml

MODEL_NAME = "YOLO11n (COCO pretrained)"
TRACKER_NAME = "ByteTrack"
PERSON_CLASS_ID = 0


class ModelLoadError(RuntimeError):
    """Raised when the YOLO weights are missing or cannot be loaded."""


def build_tracker_config(confidence, track_buffer):
    """
    Create a ByteTrack config file based on Ultralytics' default
    bytetrack.yaml, with thresholds tuned for people counting.

    ByteTrack works best when it also receives LOW-confidence boxes:
    they are used only to keep existing tracks alive through partial
    occlusion, while NEW tracks still need `confidence`.
    """
    from ultralytics.utils import ROOT

    default_path = ROOT / "cfg" / "trackers" / "bytetrack.yaml"

    with open(default_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config["tracker_type"] = "bytetrack"
    config["track_high_thresh"] = float(confidence)   # first association
    config["new_track_thresh"] = float(confidence)    # start a new ID
    config["track_low_thresh"] = 0.1                  # second association
    config["track_buffer"] = int(track_buffer)        # frames kept when lost

    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix="_bytetrack.yaml", delete=False, encoding="utf-8"
    )
    with handle:
        yaml.safe_dump(config, handle)

    return handle.name


class PersonDetector:

    def __init__(
        self,
        model_path="models/yolo11n.pt",
        confidence=0.40,
        image_size=640,
        track_buffer=60,
        device=None,
    ):
        if not os.path.isfile(model_path):
            raise ModelLoadError(
                f"YOLO model not found at '{model_path}'. "
                "Place yolo11n.pt inside the models/ folder."
            )

        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
        except Exception as error:  # wrong format, etc.
            raise ModelLoadError(
                f"Could not load the YOLO model: {error}"
            ) from error

        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.device = device  
        self.tracker_config = build_tracker_config(confidence, track_buffer)

    def track_frame(self, frame):
        """Run YOLO detection + ByteTrack on one BGR frame."""
        options = dict(
            source=frame,
            persist=True,              
            classes=[PERSON_CLASS_ID],  
            conf=0.1,                   
            tracker=self.tracker_config,
            imgsz=self.image_size,
            verbose=False,
        )
        if self.device is not None:
            options["device"] = self.device

        return self.model.track(**options)

    def close(self):
        """Remove the temporary tracker config file."""
        try:
            os.remove(self.tracker_config)
        except OSError:
            pass
