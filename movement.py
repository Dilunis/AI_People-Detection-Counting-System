"""
movement.py - OPTIONAL automatic boundary suggestion

The analyzer watches tracked people for part of the video and suggests:
  - orientation:  people moving left/right  -> Vertical line
                  people moving up/down     -> Horizontal line
  - position:     the coordinate that the largest number of moving
                  people actually travelled across
  - direction:    the dominant movement direction (suggested as IN)
  - confidence:   High / Medium / Low

"""


class MovementAnalyzer:

    def __init__(self, min_movement=40, min_track_frames=5):
        self.min_movement = min_movement
        self.min_track_frames = min_track_frames

        # track_id -> {first, last, min_x, max_x, min_y, max_y, frames}
        self.tracks = {}

    def update(self, people):

        for person in people:

            x1, y1, x2, y2 = person["bbox"]
            x = (x1 + x2) / 2.0
            y = float(y2)

            track = self.tracks.get(person["id"])

            if track is None:
                self.tracks[person["id"]] = {
                    "first": (x, y), "last": (x, y),
                    "min_x": x, "max_x": x, "min_y": y, "max_y": y,
                    "frames": 1,
                }
                continue

            track["last"] = (x, y)
            track["min_x"] = min(track["min_x"], x)
            track["max_x"] = max(track["max_x"], x)
            track["min_y"] = min(track["min_y"], y)
            track["max_y"] = max(track["max_y"], y)
            track["frames"] += 1

    def _moving_tracks(self):
        moving = []

        for track in self.tracks.values():

            if track["frames"] < self.min_track_frames:
                continue

            net_x = track["last"][0] - track["first"][0]
            net_y = track["last"][1] - track["first"][1]

            if max(abs(net_x), abs(net_y)) >= self.min_movement:
                moving.append((track, net_x, net_y))

        return moving

    @staticmethod
    def _best_line_position(ranges, size):
        """
        Choose the position (10%-90% of the frame) that lies inside the
        travelled range of the most tracks. Ties -> closest to the centre.
        """
        low = int(size * 0.10)
        high = int(size * 0.90)
        step = max(1, size // 100)
        centre = size / 2.0

        best_position = size // 2
        best_score = (-1, 0.0)

        for position in range(low, high + 1, step):
            crossed = sum(1 for lo, hi in ranges if lo <= position <= hi)
            score = (crossed, -abs(position - centre))
            if score > best_score:
                best_score = score
                best_position = position

        return best_position, best_score[0]

    def get_automatic_settings(self, width, height):

        moving = self._moving_tracks()

        if not moving:
            return {
                "orientation": "Vertical",
                "line_position": width // 2,
                "entry_direction": "negative_to_positive",
                "movement": "Insufficient movement detected",
                "confidence": "Low",
                "positive_count": 0,
                "negative_count": 0,
                "tracks_analyzed": len(self.tracks),
                "moving_tracks": 0,
                "tracks_crossing_line": 0,
            }

        total_x = sum(abs(net_x) for _, net_x, _ in moving)
        total_y = sum(abs(net_y) for _, _, net_y in moving)

        if total_x >= total_y:
            orientation = "Vertical"
            movement = "Mostly horizontal movement (left / right)"
            nets = [net_x for _, net_x, _ in moving]
            ranges = [(t["min_x"], t["max_x"]) for t, _, _ in moving]
            line_position, crossing = self._best_line_position(ranges, width)
        else:
            orientation = "Horizontal"
            movement = "Mostly vertical movement (up / down)"
            nets = [net_y for _, _, net_y in moving]
            ranges = [(t["min_y"], t["max_y"]) for t, _, _ in moving]
            line_position, crossing = self._best_line_position(ranges, height)

        positive = sum(1 for n in nets if n >= self.min_movement)
        negative = sum(1 for n in nets if n <= -self.min_movement)
        total = positive + negative

        if positive >= negative:
            entry_direction = "negative_to_positive"
            dominant = positive
        else:
            entry_direction = "positive_to_negative"
            dominant = negative

        ratio = dominant / total if total else 0.0

        # Confidence considers BOTH how one-sided the movement is
        # and how much evidence there is.
        if total >= 3 and ratio >= 0.70:
            confidence = "High"
        elif total >= 2 and ratio >= 0.55:
            confidence = "Medium"
        else:
            confidence = "Low"

        return {
            "orientation": orientation,
            "line_position": int(line_position),
            "entry_direction": entry_direction,
            "movement": movement,
            "confidence": confidence,
            "positive_count": positive,
            "negative_count": negative,
            "tracks_analyzed": len(self.tracks),
            "moving_tracks": len(moving),
            "tracks_crossing_line": crossing,
        }
