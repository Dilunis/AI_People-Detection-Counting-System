"""
pipeline.py - Video reading, processing loop and annotation.

"""

import os
import subprocess
import time

import cv2
import imageio_ffmpeg

from counter import NEGATIVE_TO_POSITIVE, PeopleCounter
from detector import PersonDetector
from movement import MovementAnalyzer
from tracker import PersonTracker

MAX_LONG_SIDE = 1280
MAX_SHORT_SIDE = 720


COLOR_IN = (74, 163, 22)        # #16A34A green
COLOR_OUT = (38, 38, 220)       # #DC2626 red
COLOR_BOX = (235, 99, 37)       # #2563EB blue
COLOR_LINE = (11, 158, 245)     # #F59E0B amber
COLOR_PANEL = (39, 24, 17)      # #111827 navy
COLOR_WHITE = (255, 255, 255)


class VideoError(RuntimeError):
    """A problem with the input or output video, safe to show to users."""


def processing_size(width, height):
    """Size used for processing (keeps aspect ratio, even numbers)."""
    long_side, short_side = max(width, height), min(width, height)
    scale = min(1.0, MAX_LONG_SIDE / long_side, MAX_SHORT_SIDE / short_side)

    new_width = max(2, int(width * scale) // 2 * 2)
    new_height = max(2, int(height * scale) // 2 * 2)
    return new_width, new_height


def _read_video_info(video_path):
    capture = cv2.VideoCapture(video_path)

    try:
        if not capture.isOpened():
            return None

        success, first_frame = capture.read()
        if not success or first_frame is None:
            return None

        fps = capture.get(cv2.CAP_PROP_FPS)
        fps_estimated = False
        if not fps or fps <= 0 or fps > 240:
            fps = 25.0
            fps_estimated = True

        width = first_frame.shape[1]
        height = first_frame.shape[0]

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count_estimated = False

        if frame_count <= 0:
           
            frame_count = 1
            while capture.grab():
                frame_count += 1
            frame_count_estimated = True

    finally:
        capture.release()

    proc_width, proc_height = processing_size(width, height)

    return {
        "path": video_path,
        "width": width,
        "height": height,
        "fps": float(fps),
        "fps_estimated": fps_estimated,
        "frame_count": frame_count,
        "frame_count_estimated": frame_count_estimated,
        "duration": frame_count / fps,
        "proc_width": proc_width,
        "proc_height": proc_height,
        "first_frame": cv2.resize(first_frame, (proc_width, proc_height)),
    }


def transcode_to_h264(input_path, output_path):
    """Re-encode a video with FFmpeg (used for codecs OpenCV cannot read)."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error",
        "-i", input_path, "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        output_path,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode == 0 and os.path.exists(output_path)


def load_video(video_path, work_dir):
    """
    Open and validate a video. If OpenCV cannot decode it, try converting
    it with FFmpeg once. Raises VideoError with a readable message.
    """
    info = _read_video_info(video_path)
    if info is not None:
        info["transcoded"] = False
        return info

    converted_path = os.path.join(work_dir, "input_converted.mp4")
    if transcode_to_h264(video_path, converted_path):
        info = _read_video_info(converted_path)
        if info is not None:
            info["transcoded"] = True
            return info

    raise VideoError(
        "The video could not be read. The file may be corrupted, empty, "
        "or encoded with an unsupported codec."
    )


def direction_labels(orientation):
    """Human names for (negative side, positive side)."""
    if orientation == "Vertical":
        return "Left", "Right"
    return "Top", "Bottom"


def describe_entry(orientation, entry_direction):
    negative, positive = direction_labels(orientation)
    if entry_direction == NEGATIVE_TO_POSITIVE:
        return f"{negative} → {positive}"
    return f"{positive} → {negative}"


def _text(frame, text, origin, scale, color, thickness):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def draw_boundary(frame, orientation, line_position, entry_direction, margin=0):
    """Counting line, optional margin band and IN / OUT direction arrows."""
    height, width = frame.shape[:2]
    scale = max(0.5, min(width, height) / 720)
    thickness = max(2, int(3 * scale))
    arrow = int(55 * scale)
    pos = int(line_position)

    # Margin band (hysteresis zone) 
    if margin > 0:
        overlay = frame.copy()
        if orientation == "Vertical":
            cv2.rectangle(overlay, (pos - int(margin), 0),
                          (pos + int(margin), height), COLOR_LINE, -1)
        else:
            cv2.rectangle(overlay, (0, pos - int(margin)),
                          (width, pos + int(margin)), COLOR_LINE, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    # Sign of the IN movement along the axis
    sign = 1 if entry_direction == NEGATIVE_TO_POSITIVE else -1

    if orientation == "Vertical":
        cv2.line(frame, (pos, 0), (pos, height), COLOR_LINE, thickness, cv2.LINE_AA)
        y_in = height - int(80 * scale)
        y_out = height - int(40 * scale)
        cv2.arrowedLine(frame, (pos - sign * arrow, y_in), (pos + sign * arrow, y_in),
                        COLOR_IN, thickness, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(frame, (pos + sign * arrow, y_out), (pos - sign * arrow, y_out),
                        COLOR_OUT, thickness, cv2.LINE_AA, tipLength=0.3)
        _text(frame, "IN", (pos + sign * arrow + (8 if sign > 0 else -45), y_in + 8),
              0.7 * scale, COLOR_IN, 2)
        _text(frame, "OUT", (pos - sign * arrow + (-60 if sign > 0 else 8), y_out + 8),
              0.7 * scale, COLOR_OUT, 2)
    else:
        cv2.line(frame, (0, pos), (width, pos), COLOR_LINE, thickness, cv2.LINE_AA)
        x_in = width - int(110 * scale)
        x_out = width - int(55 * scale)
        cv2.arrowedLine(frame, (x_in, pos - sign * arrow), (x_in, pos + sign * arrow),
                        COLOR_IN, thickness, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(frame, (x_out, pos + sign * arrow), (x_out, pos - sign * arrow),
                        COLOR_OUT, thickness, cv2.LINE_AA, tipLength=0.3)
        _text(frame, "IN", (x_in - int(45 * scale), pos + sign * arrow),
              0.6 * scale, COLOR_IN, 2)
        _text(frame, "OUT", (x_out + int(8 * scale), pos - sign * arrow),
              0.6 * scale, COLOR_OUT, 2)


def draw_people(frame, people, counter, recent_crossings):
    """Bounding boxes, ID + confidence labels and counting reference points."""
    scale = max(0.5, min(frame.shape[:2]) / 720)

    for person in people:
        x1, y1, x2, y2 = person["bbox"]

        # Flash green / red
        if person["id"] in recent_crossings:
            color = COLOR_IN if recent_crossings[person["id"]] == "IN" else COLOR_OUT

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        label = f"ID {person['id']}  {person['confidence']:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
        top = max(y1 - text_h - 8, 0)
        cv2.rectangle(frame, (x1, top), (x1 + text_w + 8, top + text_h + 8), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + text_h + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, COLOR_WHITE, 1, cv2.LINE_AA)

        # The exact point used by the counter
        ref_x, ref_y = counter.get_reference_point(person["bbox"])
        cv2.circle(frame, (int(ref_x), int(ref_y)), max(3, int(4 * scale)),
                   color, -1, cv2.LINE_AA)


def draw_stats(frame, counts, frame_number, frame_total, fps):
    """Counts panel (top-left) and frame / time stamp (bottom-left)."""
    height, width = frame.shape[:2]
    scale = max(0.5, min(width, height) / 720)

    panel_w, panel_h = int(210 * scale), int(112 * scale)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    rows = [
        (f"IN:    {counts['IN']}", COLOR_IN),
        (f"OUT:   {counts['OUT']}", COLOR_OUT),
        (f"TOTAL: {counts['TOTAL']}", COLOR_WHITE),
    ]
    for index, (text, color) in enumerate(rows):
        y = 10 + int((34 + index * 32) * scale)
        cv2.putText(frame, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75 * scale, color, 2, cv2.LINE_AA)

    seconds = frame_number / fps
    stamp = f"Frame {frame_number}/{frame_total}   {int(seconds // 60):02d}:{seconds % 60:04.1f}"
    _text(frame, stamp, (12, height - 14), 0.5 * scale, COLOR_WHITE, 1)


def boundary_preview(info, orientation, line_position, entry_direction, margin):
    """First frame with the boundary drawn on it (for the setup screen)."""
    frame = info["first_frame"].copy()
    draw_boundary(frame, orientation, line_position, entry_direction, margin)

    negative, positive = direction_labels(orientation)
    height, width = frame.shape[:2]
    scale = max(0.5, min(width, height) / 720)
    pos = int(line_position)

    if orientation == "Vertical":
        _text(frame, f"{negative} side (-)", (max(8, pos - int(200 * scale)), int(40 * scale)),
              0.7 * scale, COLOR_WHITE, 2)
        _text(frame, f"{positive} side (+)", (min(width - int(190 * scale), pos + int(15 * scale)),
              int(40 * scale)), 0.7 * scale, COLOR_WHITE, 2)
    else:
        _text(frame, f"{negative} side (-)", (int(15 * scale), max(int(30 * scale), pos - int(15 * scale))),
              0.7 * scale, COLOR_WHITE, 2)
        _text(frame, f"{positive} side (+)", (int(15 * scale), min(height - 10, pos + int(35 * scale))),
              0.7 * scale, COLOR_WHITE, 2)
    return frame


def analyze_movement(info, model_path, settings, max_seconds=20, on_progress=None):
    """Track people in the first `max_seconds` and suggest a boundary."""
    width, height = info["proc_width"], info["proc_height"]
    frame_limit = min(info["frame_count"], int(max_seconds * info["fps"]))

    detector = PersonDetector(
        model_path,
        confidence=settings["confidence"],
        track_buffer=settings["track_buffer"],
    )
    tracker = PersonTracker(detector)
    analyzer = MovementAnalyzer()
    capture = cv2.VideoCapture(info["path"])

    try:
        frame_number = 0
        while frame_number < frame_limit:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1

            if (frame.shape[1], frame.shape[0]) != (width, height):
                frame = cv2.resize(frame, (width, height))

            analyzer.update(tracker.track(frame))

            if on_progress:
                on_progress(frame_number, frame_limit)
    finally:
        capture.release()
        detector.close()

    suggestion = analyzer.get_automatic_settings(width, height)
    suggestion["frames_analyzed"] = frame_number
    return suggestion


def process_video(info, output_path, settings, model_path,
                  on_status=None, on_frame=None):
    """
    Detect, track and count people in the whole video and write an
    annotated H.264 MP4.

    settings: orientation, line_position, entry_direction, margin,
              confirm_frames, confidence, track_buffer
    on_status(text): stage changes
    on_frame(update): called after every frame with real progress data
    """
    start_time = time.perf_counter()
    width, height = info["proc_width"], info["proc_height"]
    fps = info["fps"]
    frame_total = info["frame_count"]

    def status(text):
        if on_status:
            on_status(text)

    status("Loading AI model")
    detector = PersonDetector(
        model_path,
        confidence=settings["confidence"],
        track_buffer=settings["track_buffer"],
    )
    tracker = PersonTracker(detector)

    counter = PeopleCounter(
        orientation=settings["orientation"],
        line_position=settings["line_position"],
        entry_direction=settings["entry_direction"],
        margin=settings["margin"],
        confirm_frames=settings["confirm_frames"],
        # Remember a hidden person for ~2 seconds
        max_missing_frames=max(30, int(fps * 2)),
    )

    capture = cv2.VideoCapture(info["path"])
    if not capture.isOpened():
        detector.close()
        raise VideoError("The uploaded video could not be opened for processing.")

    try:
        writer = imageio_ffmpeg.write_frames(
            output_path,
            (width, height),
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            fps=fps,
            codec="libx264",
            quality=None,
            macro_block_size=2,
            ffmpeg_log_level="error",
            output_params=["-preset", "veryfast", "-crf", "23",
                           "-movflags", "+faststart"],
        )
        writer.send(None)  # start the FFmpeg process
    except Exception as error:
        capture.release()
        detector.close()
        raise VideoError(f"Could not create the output video: {error}") from error

    status("Detecting, tracking and counting people")

    frame_number = 0
    flash_frames = max(5, int(fps * 0.6))
    recent_crossings = {}      # track_id -> (direction, frame counted)
    unique_ids = set()
    max_people_in_frame = 0
    writer_closed = False

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1

            if (frame.shape[1], frame.shape[0]) != (width, height):
                frame = cv2.resize(frame, (width, height))

            # 1. Detection + tracking
            people = tracker.track(frame)
            unique_ids.update(person["id"] for person in people)
            max_people_in_frame = max(max_people_in_frame, len(people))

            # 2. Counting completed crossings
            new_events = counter.update(people, frame_number)
            for event in new_events:
                event["time_s"] = round(frame_number / fps, 2)
                recent_crossings[event["track_id"]] = (event["direction"], frame_number)

            recent_crossings = {
                tid: value for tid, value in recent_crossings.items()
                if frame_number - value[1] <= flash_frames
            }
            counts = counter.get_counts()

            
            draw_boundary(frame, settings["orientation"],
                          settings["line_position"], settings["entry_direction"])
            draw_people(frame, people, counter,
                        {tid: value[0] for tid, value in recent_crossings.items()})
            draw_stats(frame, counts, frame_number, frame_total, fps)

            
            try:
                writer.send(frame)
            except Exception as error:
                raise VideoError(f"Writing the output video failed: {error}") from error

            if on_frame:
                on_frame({
                    "frame_number": frame_number,
                    "frame_total": frame_total,
                    "video_time": frame_number / fps,
                    "elapsed": time.perf_counter() - start_time,
                    "counts": counts,
                    "new_events": new_events,
                    "people_in_frame": len(people),
                    "frame": frame,
                })

        status("Generating annotated video")
        writer.close()
        writer_closed = True

    finally:
        capture.release()
        detector.close()
        if not writer_closed:
            try:
                writer.close()
            except Exception:
                pass

    if frame_number == 0:
        raise VideoError("No frames could be read from the video.")

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise VideoError("The annotated video was not created.")

    processing_time = time.perf_counter() - start_time

    return {
        "counts": counter.get_counts(),
        "events": list(counter.events),
        "frames_processed": frame_number,
        "processing_time": processing_time,
        "processing_fps": frame_number / processing_time if processing_time else 0.0,
        "unique_track_ids": len(unique_ids),
        "max_people_in_frame": max_people_in_frame,
        "settings": dict(settings),
    }
