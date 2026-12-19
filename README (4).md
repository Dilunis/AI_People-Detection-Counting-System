# AI People Detection & Bidirectional Counting System

A Streamlit web application that detects people in an uploaded MP4 video with a
pretrained **YOLO11n** model, tracks them with **ByteTrack**, and counts
**completed crossings** of a configurable counting line in both directions
(**IN** and **OUT**).

Prepared for the **WEBTEZZA PVT LTD – AI Developer Intern Technical Assessment**.

- **Live application:** https://ai-detection-counting-system.streamlit.app/
- **Screen recording:** [Watch the demo (Google Drive)](https://drive.google.com/file/d/1vi9zoqlYtpaXqHRBdaWNrg2qCtCXLFBj/view?usp=sharing)

---

## Features

- MP4 upload (max 30 MB, up to 1280×720) with validation and clear error messages
- Video details: name, size, resolution, duration, FPS, frame count
- **Configurable counting boundary**
  - Orientation: vertical or horizontal line
  - Line position slider (pixel coordinate)
  - **Where is the EXIT?** People walking towards the exit are counted as **OUT**, and people coming in from the exit as **IN**.
  - Preview of the line on the first frame, with the EXIT side and Inside labelled
- Optional **Suggest line automatically**: analyses movement and suggests an orientation and line position. It is applied only if the user clicks *Apply suggestion*.
- Live processing view: annotated frame, IN / OUT / Total metrics, video timeline, progress bar
- Final results: Total IN, Total OUT, Total crossings, the boundary used and the processing time
- Annotated output video (boxes, track IDs, counting line, IN/OUT/TOTAL), playable in the browser and downloadable
- A new upload resets all counts, results and settings

## Project structure

```text
├── app.py                 # Streamlit UI, video validation, processing loop, results
├── detector.py            # YOLO11n model + ByteTrack configuration
├── tracker.py             # Converts tracker output to [{id, bbox, confidence}]
├── counter.py             # Bidirectional line-crossing logic
├── movement.py            # Optional automatic line suggestion
├── models/yolo11n.pt      # Pretrained YOLO11n weights
├── tests/
│   ├── test_counter.py       # Unit tests for the counting logic
│   └── make_test_videos.py   # Creates the synthetic test clips
├── videos/                # Synthetic test clips
├── .streamlit/config.toml # 30 MB upload limit
├── requirements.txt       # Python dependencies
└── packages.txt           # System libraries for Streamlit Cloud
```

Per-frame flow: `frame → PersonTracker.track() (YOLO11n + ByteTrack) → PeopleCounter.update() → draw → video writer`

## Setup

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv venv
# Windows: venv\Scripts\activate      macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501. The model file `models/yolo11n.pt` is included in the repository.

Run the counting unit tests:

```bash
pip install pytest
python -m pytest -q
```

## Dependencies

| Package | Purpose |
|---|---|
| torch, torchvision (CPU build) | Required by Ultralytics; the CPU build keeps the install small |
| ultralytics-opencv-headless | YOLO11n detection and ByteTrack tracking(Ultralytics built on headless OpenCV, so the server needs no GUI libraries) |
| lap | Assignment solver required by ByteTrack |
| streamlit | Web interface |
| opencv-python-headless | Video reading, drawing annotations, writing frames |
| imageio-ffmpeg | Bundled FFmpeg, converts the output to browser-playable H.264 |
| numpy, PyYAML | Data handling, tracker configuration |

## Model choice – YOLO11n

- Pretrained on COCO; only the **person** class (class 0) is used.
- The **nano** model was chosen because the app must run on a CPU without a GPU, including on a free cloud host. It is the fastest YOLO11 model, with acceptable accuracy for people at normal distances.
- Input size 640. Confidence 0.40 is required to start a new track.

## Tracker choice – ByteTrack

- Used through Ultralytics `model.track(persist=True)`. It gives every person a track ID that stays the same across frames.
- ByteTrack also matches **low-confidence** detections to existing tracks, which helps keep IDs through partial occlusion. The detector therefore passes boxes down to confidence 0.1 to the tracker, while new tracks still need 0.40.
- `track_buffer` = 60 frames: a lost track is remembered for about 2 seconds.
- A new detector and tracker are created for every run, so IDs from a previous video never affect the next one.

## Counting logic (`counter.py`)

1. **Reference point:** the box centre for a vertical line; the bottom of the box (the feet) for a horizontal line.
2. **Side with a margin (hysteresis):** −1 if the point is more than 20 px on the negative side (left / top), +1 if more than 20 px on the positive side (right / bottom), and 0 inside the margin band. A 0 is ignored.
3. Each track ID remembers its **stable side**.
4. When a person is seen on the **opposite** side, a candidate crossing starts. It is **confirmed** after 2 frames on the new side. A person already more than 40 px past the line is confirmed immediately, so fast walkers are not missed.
5. If the person returns to the original side before confirmation, the candidate is **cancelled**. Approaching the line and turning back is not counted.
6. A confirmed crossing in the IN direction adds to **IN**; the opposite direction adds to **OUT**. The stable side then flips, so the same person must make a full crossing back before they can be counted again. This prevents repeat counts from someone standing near the line.
7. **Temporary disappearance:** a track's state is kept for 60 frames while it is missing. If the person reappears on the other side, the crossing is counted.
8. **EXIT side → direction:** people coming IN start on the exit side. Exit on Left / Top means IN = negative → positive; exit on Right / Bottom means IN = positive → negative.

`Total crossings = IN + OUT`. These are crossing events, not unique people: a person who enters and later leaves gives one IN and one OUT.

| Situation | Result |
|---|---|
| Walks across and stays on the far side for 2 frames | 1 event |
| Crosses fast and is already more than 40 px past the line | 1 event (confirmed immediately) |
| Approaches, enters the margin band or touches the line, turns back | 0 events |
| Jitters or stands on the line | 0 events (stays inside the margin band) |
| Crosses, then crosses back later | 1 IN + 1 OUT (two events) |
| Stays on the far side for many frames | Still only 1 event |
| Several people at once, opposite directions | Each track ID has its own state |
| Hidden for less than 60 frames, same ID returns on the other side | Counted |
| ByteTrack gives a new ID during the crossing | The crossing can be missed (never double-counted) |
| First seen inside the margin band | Not counted until a later full crossing |

## Test summary

### Unit tests (`tests/test_counter.py`)
16 tests with scripted tracks cover: both directions, turn-back, a brief overshoot, jitter on the line, standing after a crossing, simultaneous crossings, opposite directions, temporary disappearance, long disappearance, fast crossing, enter-then-exit, horizontal line, first seen inside the margin, and counts matching the event log. **All 16 pass.**

### Video clips (processed with the app)

The two synthetic clips move real photos of people (from Ultralytics' sample image `bus.jpg`) along scripted paths. The correct counts are therefore known exactly; the clips can be recreated with `python tests/make_test_videos.py`. The third clip is real footage.

| Test clip | Boundary | Expected IN | Actual IN | Expected OUT | Actual OUT | Observations |
|---|---|---:|---:|---:|---:|---|
| People_Walking_Free_Stock_Footage.mp4 (real, 1280×720, 116.7 s, 3497 frames) | Vertical x=737, EXIT Right  | 3 | 22 | 1 | 34 | Hand-held camera that walks with the crowd and several scene cuts (Oxford Street → riverside bridge). Most people walk towards or away from the camera, not across the line, so many are never counted. When the scene changes, the line lands on a new place, and people near it can be counted by mistake. This clip does not suit a fixed counting line; see the notes below|
| The_CCTV_People_Demo_2.mp4 (real, 1280×720, 77.4 s, 1935 frames) | Vertical x=640, EXIT Right | 1 | 11 | 2 | 14 | Fixed rainy-street CCTV camera. People walk along the pavement (towards / away from the camera) and some cross the street; many carry umbrellas. A vertical line at x=640 counts only sideways movement, so people walking straight along the pavement on one side of the line are not counted. Umbrellas and partial occlusion near the shop front can cause ID switches. The last ~4 s is a title card with no people  |
|Pedestrian_flow_bottlenecks.mp4 (real, 1280×720, 10.6 s, 312 frames) | Vertical x=457, EXIT Right | _[count manually]_ | 5 | _[count manually]_ | 6| Station concourse with two openings and a dense crowd near the shop on the left. The line is placed where people from the middle opening and people heading to the right-hand EXIT both cross. See the failure notes below |

**Failure notes for the real clip:**
- With the line at **x=950** (in front of the right-hand EXIT door) the app counted **IN 0 / OUT 4**. People who enter through the middle opening never reach that line, so they were missed. Moving the line to x=464 (the suggested position) captured them (**IN 3 / OUT 5**).
- People who were already between the line and the door in the first frame are never counted, because they don't cross the line during the video.
- Dense crowd near the shop on the left: overlapping people can share or swap IDs, so some crossings may be missed.
- The camera is hand-held and moves slightly near the end of the clip.
- **Notes for the People Walking clip:**
- The camera is hand-held and moves with the people, so a line fixed in image coordinates does not stay at one place in the real scene.
- The clip contains several scene cuts. After each cut the line falls on a different part of the street.
- Most people walk along the street (towards or away from the camera), so a vertical line catches only those who move sideways across it. The automatic suggestion was x = 992 (Medium confidence); x = 737 was used.
- Result: IN 22 / OUT 34. These counts should be treated as unreliable for this type of footage.


## Known limitations

- **ID switches:** if ByteTrack gives a person a new ID while they are crossing (heavy occlusion, crowds), that crossing can be missed. It is never double-counted.
- **Already past the line:** people who are past the line in the first frame are not counted, because no crossing is observed.
- **First seen inside the margin band:** their starting side is unknown, so their first crossing is not counted.
- **One straight line:** a scene with several entrances may need the line placed carefully, and one line may not cover every entrance.
- **Fixed camera assumed:** camera movement shifts people relative to the line.
- **Small or distant people:** YOLO11n (nano) can miss them.
- **Video limits:** MP4 only, 30 MB maximum (the assessment asks for at least 25 MB), up to 1280×720. Larger resolutions are rejected with an error message.
- **Speed:** processing on a CPU is slower than real time. The app shows the measured processing time.
- **Automatic suggestion** suggests only the orientation and line position; it cannot know where the exit is, so the user always chooses the exit side.

## AI tools and external code disclosure

- **AI tools:** Claude (Anthropic) was used to review my code, find bugs, and help write the updated `counter.py` (confirmation frames, turn-back handling, event log), `detector.py` (ByteTrack configuration), `movement.py` (suggestion logic), the boundary configuration UI in `app.py`, the unit tests, the test-video script and this README.
- **My own work:** Built the first working version of the application myself: the Streamlit
    interface, video upload and validation, YOLO11n person detection with
    ByteTrack tracking (`detector.py`, `tracker.py`), a first line-crossing
    counter with a stable-side margin (`counter.py`), automatic movement
    analysis (`movement.py`), the live preview with IN / OUT metrics and the
    H.264 output video with a download button.
  - Chose YOLO11n and ByteTrack so the app can run on a CPU and on free hosting.
  - Identified from the pedestrian test clip that counting must follow the real
    exit door (people walking towards the exit = OUT, people coming in = IN),
    which led to the "Where is the EXIT?" option.
  - Decided to keep my original simple, single-page UI layout and header
    instead of a more complex dashboard.
  - Noticed that people already near the exit door were not counted, and
    evaluated a zone-based alternative before deciding to keep line-crossing
    counting (documented under Known limitations).
  - Set up the GitHub repository and deployed the app on Streamlit Community
    Cloud, including fixing the OpenCV dependency error during deployment.
- **What I verified and modified myself:**  Ran the application locally and on the hosted URL with the test clips
    listed in the Test summary.
  - Compared the results for different line positions on the pedestrian clip
    (x = 950 and x = 464) and recorded the observations above.
  - Changed the upload limit from 25 MB to 30 MB.
  - Integrated the AI-suggested Counting Boundary section into my own `app.py`.
- **External code / assets:** Ultralytics YOLO11n pretrained weights and its built-in ByteTrack implementation; Ultralytics sample image `bus.jpg` (used only to create the synthetic test clips); Streamlit, OpenCV and FFmpeg via imageio-ffmpeg.

## Deployment

| Item | Value |
|---|---|
| Hosting | Streamlit Community Cloud |
| URL | https://ai-detection-counting-system.streamlit.app/ |
| Hardware | CPU only – shared Streamlit Community Cloud instance (no GPU) |
| Example processing time | 10.6 s clip (1280×720, 312 frames) → 48.3 s |
