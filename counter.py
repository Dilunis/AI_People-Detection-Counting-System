"""
counter.py - Bidirectional line-crossing counter.

Every tracked person is reduced to ONE reference point:
     - Vertical boundary   -> horizontal centre of the box  (x)
     - Horizontal boundary -> bottom of the box (feet)      (y)

The reference point is turned into a "side" using a margin (hysteresis)
   around the line:
       -1  = clearly on the negative side (left / top)
        0  = inside the margin band (undecided - ignored)
       +1  = clearly on the positive side (right / bottom)

Each track ID remembers its last STABLE side (-1 or +1).

Total crossings = IN + OUT 
"""

NEGATIVE_TO_POSITIVE = "negative_to_positive"
POSITIVE_TO_NEGATIVE = "positive_to_negative"


class PeopleCounter:

    def __init__(
        self,
        orientation="Vertical",
        line_position=640,
        entry_direction=NEGATIVE_TO_POSITIVE,
        margin=20,
        confirm_frames=2,
        max_missing_frames=60,
    ):
        if orientation not in ("Vertical", "Horizontal"):
            raise ValueError("orientation must be 'Vertical' or 'Horizontal'")

        if entry_direction not in (NEGATIVE_TO_POSITIVE, POSITIVE_TO_NEGATIVE):
            raise ValueError("invalid entry_direction")

        self.orientation = orientation
        self.line_position = float(line_position)
        self.entry_direction = entry_direction
        self.margin = max(0.0, float(margin))
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_missing_frames = max(1, int(max_missing_frames))
        self.fast_confirm_distance = max(2 * self.margin, 1.0)
        self.people_states = {}
        self.in_count = 0
        self.out_count = 0
        self.events = []

        self.frame_number = 0

   

    def get_reference_point(self, bbox):
        """Point of the bounding box used for counting (x, y)."""
        x1, y1, x2, y2 = bbox

        if self.orientation == "Vertical":
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

        return ((x1 + x2) / 2.0, float(y2))

    def get_position(self, bbox):
        """Reference coordinate along the axis that crosses the line."""
        x, y = self.get_reference_point(bbox)
        return x if self.orientation == "Vertical" else y

    def get_stable_side(self, position):
        difference = position - self.line_position

        if difference > self.margin:
            return 1

        if difference < -self.margin:
            return -1

        return 0  

    @staticmethod
    def _direction_name(from_side, to_side):
        if from_side == -1 and to_side == 1:
            return NEGATIVE_TO_POSITIVE
        return POSITIVE_TO_NEGATIVE

   

    def update(self, people, frame_number=None):
        """
        people: list of {"id": int, "bbox": (x1, y1, x2, y2), ...}
        Returns a list of crossing events confirmed in THIS frame.
        """
        if frame_number is None:
            self.frame_number += 1
        else:
            self.frame_number = int(frame_number)

        new_events = []
        seen_ids = set()

        for person in people:

            track_id = person["id"]

            # Defensive: ignore duplicate IDs in the same frame
            if track_id in seen_ids:
                continue
            seen_ids.add(track_id)

            position = self.get_position(person["bbox"])
            current_side = self.get_stable_side(position)

            state = self.people_states.get(track_id)

           
            if state is None:
                state = {
                    "stable_side": current_side if current_side != 0 else None,
                    "candidate_side": None,
                    "candidate_frames": 0,
                    "last_seen": self.frame_number,
                }
                self.people_states[track_id] = state
                continue

            state["last_seen"] = self.frame_number

           
            if state["stable_side"] is None:
                if current_side != 0:
                    state["stable_side"] = current_side
                continue

           
            if current_side == 0:
                continue

            # Back on the original side -> cancel candidate
            if current_side == state["stable_side"]:
                state["candidate_side"] = None
                state["candidate_frames"] = 0
                continue

            # On the opposite side
            if state["candidate_side"] != current_side:
                state["candidate_side"] = current_side
                state["candidate_frames"] = 0

            state["candidate_frames"] += 1

            far_past_line = (
                abs(position - self.line_position) >= self.fast_confirm_distance
            )

            if state["candidate_frames"] < self.confirm_frames and not far_past_line:
                continue

            
            crossing = self._direction_name(state["stable_side"], current_side)

            if crossing == self.entry_direction:
                self.in_count += 1
                label = "IN"
            else:
                self.out_count += 1
                label = "OUT"

            event = {
                "frame": self.frame_number,
                "track_id": track_id,
                "direction": label,
                "crossing": crossing,
            }
            self.events.append(event)
            new_events.append(event)

            # The new side becomes the stable side
           
            state["stable_side"] = current_side
            state["candidate_side"] = None
            state["candidate_frames"] = 0

        self._forget_old_tracks()

        return new_events

    def _forget_old_tracks(self):
        expired_ids = [
            track_id
            for track_id, state in self.people_states.items()
            if self.frame_number - state["last_seen"] > self.max_missing_frames
        ]

        for track_id in expired_ids:
            del self.people_states[track_id]

    

    def get_counts(self):
        return {
            "IN": self.in_count,
            "OUT": self.out_count,
            "TOTAL": self.in_count + self.out_count,
        }
