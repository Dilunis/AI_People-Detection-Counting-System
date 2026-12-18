"""
tracker.py - Converts Ultralytics ByteTrack results into a simple list of
tracked people
    [{"id": 3, "bbox": (x1, y1, x2, y2), "confidence": 0.87}, ...]
"""


class PersonTracker:

    def __init__(self, detector):
        self.detector = detector

    def track(self, frame):

        results = self.detector.track_frame(frame)

        tracked_people = []

        for result in results:

            boxes = result.boxes

            if boxes is None or boxes.id is None:
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()

            for box, track_id, confidence in zip(xyxy, ids, confidences):

                x1, y1, x2, y2 = box

                tracked_people.append({
                    "id": int(track_id),
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": float(confidence),
                })

        return tracked_people
