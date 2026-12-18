import os
import cv2
import tempfile
import subprocess
import streamlit as st
import imageio_ffmpeg

from detector import PersonDetector
from tracker import PersonTracker
from counter import PeopleCounter
from movement import MovementAnalyzer


st.set_page_config(
    page_title="AI People Detection & Counting",
    page_icon="👥",
    layout="wide"
)
st.markdown(
    """
    <style>
    .block-container {padding-top: 3rem;}
    .app-header {
        background: linear-gradient(135deg, #111827 0%, #1E3A8A 100%);
        border-radius: 20px; padding: 30px 30px; margin-bottom: 1rem;
    }
    .app-header h1 {color: #FFFFFF; font-size: 2.2rem; margin: 0 0 6px 0; padding: 0;}
    .app-header p {color: #CBD5E1; margin: 0; font-size: 1rem;}
    </style>
    <div class="app-header">
      <h1>AI People Detection &amp; Counting System</h1>
      <p>People Detection, Tracking & Bidirectional Counting</p>
    </div>
    """,
    unsafe_allow_html=True,
)



MODEL_PATH = "models/yolo11n.pt"

OUTPUT_FOLDER = "outputs"

# maximum upload size is 25 MB
MAX_FILE_SIZE_MB = 30
MAX_FILE_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024

MAX_WIDTH = 1280
MAX_HEIGHT = 720

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def side_names(orientation):
    """Names of the (negative side, positive side) of the line."""
    if orientation == "Vertical":
        return "Left", "Right"
    return "Top", "Bottom"


def entry_direction_from_exit(orientation, exit_side):
    """
    People LEAVING walk towards the exit  -> OUT
    People ENTERING walk away from it     -> IN
    So IN always starts on the exit side.
        Exit on Left / Top     -> IN = negative_to_positive
        Exit on Right / Bottom -> IN = positive_to_negative
    """
    negative_side, _ = side_names(orientation)

    if exit_side == negative_side:
        return "negative_to_positive"

    return "positive_to_negative"


def direction_text(orientation, direction):
    negative_side, positive_side = side_names(orientation)

    if direction == "negative_to_positive":
        return f"{negative_side} → {positive_side}"

    return f"{positive_side} → {negative_side}"


def draw_boundary_preview(frame, orientation, line_position, exit_side):
    """First frame with the counting line and the EXIT side marked."""
    preview = frame.copy()
    frame_height, frame_width = preview.shape[:2]

    negative_side, _ = side_names(orientation)
    exit_is_negative = exit_side == negative_side

    if orientation == "Vertical":

        cv2.line(preview, (line_position, 0),
                 (line_position, frame_height), (0, 255, 255), 3)

        left_label = "EXIT side" if exit_is_negative else "Inside"
        right_label = "Inside" if exit_is_negative else "EXIT side"

        cv2.putText(preview, left_label, (max(10, line_position - 170), 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(preview, right_label,
                    (min(frame_width - 170, line_position + 15), 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    else:

        cv2.line(preview, (0, line_position),
                 (frame_width, line_position), (0, 255, 255), 3)

        top_label = "EXIT side" if exit_is_negative else "Inside"
        bottom_label = "Inside" if exit_is_negative else "EXIT side"

        cv2.putText(preview, top_label, (20, max(30, line_position - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(preview, bottom_label,
                    (20, min(frame_height - 10, line_position + 40)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return preview


def apply_suggestion():
    """Copy the automatic suggestion into the boundary controls."""
    suggestion = st.session_state.get("suggestion")

    if suggestion:

        st.session_state["cfg_orientation"] = suggestion["orientation"]

        if suggestion["orientation"] == "Vertical":
            st.session_state["cfg_line_x"] = suggestion["line_position"]
        else:
            st.session_state["cfg_line_y"] = suggestion["line_position"]



st.divider()

uploaded_file = st.file_uploader(
    f"Upload an MP4 video (max {MAX_FILE_SIZE_MB} MB)",
    type=["mp4"],

)

if uploaded_file is None:

    st.info("Please upload a video to continue.")

    st.stop()


video_bytes = uploaded_file.getvalue()


if len(video_bytes) > MAX_FILE_SIZE:

    st.error(f"Video file exceeds the {MAX_FILE_SIZE_MB} MB limit.")

    st.stop()


new_video = (
    "uploaded_video_name" not in st.session_state
    or st.session_state["uploaded_video_name"] != uploaded_file.name
    or st.session_state.get("uploaded_video_bytes") != video_bytes
)

if new_video:

    st.session_state["uploaded_video_name"] = uploaded_file.name

    st.session_state["uploaded_video_bytes"] = video_bytes

    st.session_state.pop("final_counts", None)

    st.session_state.pop("processed_video", None)

    st.session_state.pop("used_settings", None)

    st.session_state.pop("suggestion", None)




with tempfile.NamedTemporaryFile(
    delete=False,
    suffix=".mp4"
) as temp_file:

    temp_file.write(video_bytes)

    input_video_path = temp_file.name


# VIDEO INFORMATION

cap = cv2.VideoCapture(input_video_path)

if not cap.isOpened():

    os.remove(input_video_path)

    st.error("Unable to open the uploaded video.")

    st.stop()


fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25.0


total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

cap.release()


# RESOLUTION VALIDATION


if width > MAX_WIDTH or height > MAX_HEIGHT:

    os.remove(input_video_path)

    st.error(
        f"Video resolution is {width} × {height}. "
        "Maximum allowed resolution is 1280 × 720."
    )

    st.stop()


if total_frames <= 0:

    os.remove(input_video_path)

    st.error("The video contains no readable frames.")

    st.stop()


duration = total_frames / fps



st.success("Video uploaded successfully.")

st.write(
    f"**{uploaded_file.name}** · "
    f"{len(video_bytes) / (1024 * 1024):.2f} MB · "
    f"{width} × {height} · "
    f"{duration:.1f} s · "
    f"{fps:.2f} FPS · "
    f"{total_frames} frames"
)



cap = cv2.VideoCapture(input_video_path)

success, first_frame = cap.read()

cap.release()

if not success:

    os.remove(input_video_path)

    st.error("Unable to read the video.")

    st.stop()


if new_video or "cfg_orientation" not in st.session_state:

    st.session_state["cfg_orientation"] = "Vertical"

    st.session_state["cfg_line_x"] = width // 2

    st.session_state["cfg_line_y"] = height // 2

    st.session_state["cfg_exit_vertical"] = "Right"

    st.session_state["cfg_exit_horizontal"] = "Top"




def analyze_video(video_path, frame_width, frame_height):

    analysis_cap = cv2.VideoCapture(video_path)

    detector = PersonDetector(MODEL_PATH)

    tracker = PersonTracker(detector)

    movement_analyzer = MovementAnalyzer()

    frame_total = int(
        analysis_cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    analysis_progress = st.progress(0)

    analysis_status = st.empty()

    frame_number = 0

    while True:

        success, frame = analysis_cap.read()

        if not success:
            break

        frame_number += 1

        people = tracker.track(frame)

        movement_analyzer.update(people)

        progress = min(
            frame_number / max(frame_total, 1),
            1.0
        )

        analysis_progress.progress(progress)

        if frame_number % 10 == 0:

            analysis_status.write(
                f"Analyzing video: "
                f"{frame_number}/{frame_total} frames"
            )

    analysis_cap.release()

    if hasattr(detector, "close"):
        detector.close()

    analysis_progress.empty()

    analysis_status.empty()

    # Generate automatic settings

    settings = movement_analyzer.get_automatic_settings(
        frame_width,
        frame_height
    )

    return settings


# COUNTING BOUNDARY

st.divider()

st.subheader("Counting Boundary")

settings_col, preview_col = st.columns([2, 3])

with settings_col:

    orientation = st.radio(
        "Boundary orientation",
        ["Vertical", "Horizontal"],
        key="cfg_orientation",
        horizontal=True
    )

    if orientation == "Vertical":

        line_position = st.slider(
            "Line position (X coordinate, pixels)",
            0,
            width - 1,
            key="cfg_line_x"
        )

        exit_side = st.radio(
            "Where is the EXIT?",
            ["Right", "Left"],
            key="cfg_exit_vertical",
            horizontal=True
        )

    else:

        line_position = st.slider(
            "Line position (Y coordinate, pixels)",
            0,
            height - 1,
            key="cfg_line_y"
        )

        exit_side = st.radio(
            "Where is the EXIT?",
            ["Top", "Bottom"],
            key="cfg_exit_horizontal",
            horizontal=True
        )

    # The exit side decides the IN / OUT directions

    entry_direction = entry_direction_from_exit(orientation, exit_side)

    out_direction = (
        "positive_to_negative"
        if entry_direction == "negative_to_positive"
        else "negative_to_positive"
    )

    st.write(
        f"**OUT** = going towards the exit "
        f"({direction_text(orientation, out_direction)})"
    )

    st.write(
        f"**IN** = coming in from the exit "
        f"({direction_text(orientation, entry_direction)})"
    )

    st.caption(f"Counter direction setting: `{entry_direction}`")



    if st.button("Suggest line automatically"):

        try:

            st.session_state["suggestion"] = analyze_video(
                input_video_path,
                width,
                height
            )

        except Exception as error:

            st.error(f"Movement analysis failed: {error}")

    suggestion = st.session_state.get("suggestion")

    if suggestion:

        axis = "X" if suggestion["orientation"] == "Vertical" else "Y"

        negative_side, positive_side = side_names(suggestion["orientation"])

        message = (
            f"Suggested: **{suggestion['orientation']}** line at "
            f"**{axis} = {suggestion['line_position']}** "
            f"(confidence: {suggestion['confidence']})."
        )

        if "crossing_positive" in suggestion:

            message += (
                f"  \nAt this line {suggestion['crossing_positive']} people crossed "
                f"{negative_side} → {positive_side} and "
                f"{suggestion['crossing_negative']} crossed "
                f"{positive_side} → {negative_side}."
            )

        message += " Choose the exit side yourself."

        st.info(message)

        st.button("Apply suggestion", on_click=apply_suggestion)

with preview_col:

    boundary_preview = draw_boundary_preview(
        first_frame,
        orientation,
        int(line_position),
        exit_side
    )

    st.image(
        cv2.cvtColor(boundary_preview, cv2.COLOR_BGR2RGB),
        caption="Counting line preview",
        width="stretch"
    )


def process_video(
    video_path,
    output_path,
    orientation,
    line_position,
    entry_direction
):

    video = cv2.VideoCapture(video_path)

    video_fps = video.get(cv2.CAP_PROP_FPS)

    if video_fps <= 0:
        video_fps = 25.0

    frame_width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    frame_height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    frame_total = int(
        video.get(cv2.CAP_PROP_FRAME_COUNT)
    )


    # Create a fresh tracking model

    detector = PersonDetector(MODEL_PATH)

    tracker = PersonTracker(detector)


    # Create counter

    counter = PeopleCounter(
        orientation=orientation,
        line_position=line_position,
        entry_direction=entry_direction,
        margin=20,
        max_missing_frames=60
    )


    # Create output video writer

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        video_fps,
        (frame_width, frame_height)
    )

    if not writer.isOpened():

        video.release()

        raise RuntimeError(
            "Unable to create output video."
        )


    # Live UI placeholders

    preview_placeholder = st.empty()

    col1, col2, col3 = st.columns(3)

    in_placeholder = col1.empty()

    out_placeholder = col2.empty()

    total_placeholder = col3.empty()

    timeline_placeholder = st.empty()

    progress_placeholder = st.progress(0)

    status_placeholder = st.empty()


    frame_number = 0

    update_interval = 3

    try:

        while True:

            success, frame = video.read()

            if not success:
                break

            frame_number += 1

            people = tracker.track(frame)

            events = counter.update(people)

            counts = counter.get_counts()

            in_count = counts["IN"]

            out_count = counts["OUT"]

            total_count = counts["TOTAL"]

            if orientation == "Vertical":

                cv2.line(
                    frame,
                    (line_position, 0),
                    (line_position, frame_height),
                    (0, 255, 255),
                    3
                )

            else:

                cv2.line(
                    frame,
                    (0, line_position),
                    (frame_width, line_position),
                    (0, 255, 255),
                    3
                )


            for person in people:

                track_id = person["id"]

                x1, y1, x2, y2 = person["bbox"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"ID: {track_id}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )


            cv2.rectangle(
                frame,
                (10, 10),
                (250, 115),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                f"IN: {in_count}",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"OUT: {out_count}",
                (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 100, 255),
                2
            )

            cv2.putText(
                frame,
                f"TOTAL: {total_count}",
                (25, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )


            writer.write(frame)


            if (
                frame_number % update_interval == 0
                or events
                or frame_number == frame_total
            ):

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                preview_placeholder.image(
                    rgb_frame,
                    caption="Live People Detection and Counting",
                    width="stretch"
                )

                in_placeholder.metric(
                    "IN",
                    in_count
                )

                out_placeholder.metric(
                    "OUT",
                    out_count
                )

                total_placeholder.metric(
                    "Total Crossings",
                    total_count
                )

                current_time = frame_number / video_fps

                timeline_placeholder.write(
                    f"Video Timeline: {current_time:.1f}s / "
                    f"{frame_total / video_fps:.1f}s"
                )

                progress = min(
                    frame_number / max(frame_total, 1),
                    1.0
                )

                progress_placeholder.progress(progress)

                status_placeholder.info(
                    f"Processing frame {frame_number} "
                    f"of {frame_total}"
                )

    finally:

        video.release()

        writer.release()

        if hasattr(detector, "close"):
            detector.close()


    progress_placeholder.progress(1.0)

    status_placeholder.success(
        "People detection and counting completed!"
    )

    return counter.get_counts()

st.divider()

if st.button(
    "Start Detection & Counting",
    type="primary",
    width="stretch"
):

    st.session_state.pop("final_counts", None)

    st.session_state.pop("processed_video", None)

    raw_output_path = os.path.join(
        OUTPUT_FOLDER,
        "processed_video_raw.mp4"
    )

    final_output_path = os.path.join(
        OUTPUT_FOLDER,
        "processed_video.mp4"
    )


    try:

       

        st.write("### People Detection & Counting")

        final_counts = process_video(
            input_video_path,
            raw_output_path,
            orientation,
            int(line_position),
            entry_direction
        )

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        conversion = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                raw_output_path,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                final_output_path
            ],
            capture_output=True,
            text=True
        )

        if conversion.returncode != 0:

            raise RuntimeError(
                "H.264 video conversion failed: "
                + conversion.stderr[-1500:]
            )


        #  SAVE RESULTS
      
        with open(final_output_path, "rb") as file:

            st.session_state["processed_video"] = file.read()

        st.session_state["final_counts"] = final_counts

        st.session_state["used_settings"] = {
            "orientation": orientation,
            "line_position": int(line_position),
            "exit_side": exit_side,
            "entry_direction": entry_direction,
        }

    except Exception as error:

        st.error(
            f"An error occurred: {error}"
        )

    finally:

        if os.path.exists(input_video_path):

            os.remove(input_video_path)

        if os.path.exists(raw_output_path):

            os.remove(raw_output_path)


if "processed_video" in st.session_state:

    st.divider()

    st.subheader(" Processed Video")

    processed_video = st.session_state["processed_video"]

    st.video(processed_video)

    st.download_button(
        label="Download Processed Video",
        data=processed_video,
        file_name="people_counting_result.mp4",
        mime="video/mp4",
        width="stretch"
    )