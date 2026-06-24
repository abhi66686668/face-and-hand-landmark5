# AI Vision System — Face & Hand Detection with Virtual Drawing and Mouse Control

A real-time AI Vision System built with **MediaPipe** and **OpenCV** that turns your webcam into an interactive controller. Using only hand gestures and eye blinks, you can draw on screen, control your mouse cursor, click, and switch colors — no physical input device needed.

---

## Features

- **Virtual Drawing Board** — Draw on screen using your index finger with smooth line rendering
- **Color Picker Toolbar** — Switch between Red, Green, Blue, and Eraser by pointing at the on-screen toolbar
- **Virtual Mouse** — Move the system cursor using 3 fingers; pinch thumb + index to click
- **Eye Blink Detection** — Tracks blink count and blink duration using Eye Aspect Ratio (EAR) via Face Mesh
- **Gesture Recognition** — 5 distinct hand gestures mapped to different modes
- **Canvas Clear** — Make a fist to clear the entire drawing canvas instantly
- **Real-Time FPS Display** — Live frame rate shown on screen
- **Fullscreen Mode** — Runs in fullscreen with 1280×720 webcam resolution

---

## Gesture Controls

| Gesture | Fingers Up | Action |
|---------|-----------|--------|
| Index only | `[0,1,0,0,0]` | **DRAW** — draw on canvas with index fingertip |
| Index + Middle | `[0,1,1,0,0]` | **SELECT** — hover over toolbar to pick color |
| Index + Middle + Ring | `[0,1,1,1,0]` | **MOUSE** — move system cursor; pinch to click |
| Fist | `[0,0,0,0,0]` | **CLEAR** — wipe the drawing canvas |

---

## How It Works

### Hand Tracking (MediaPipe Hands)
- Detects 21 hand landmarks per hand at up to 85% confidence
- `fingers_up()` checks each finger's tip vs. PIP joint position to determine which fingers are raised
- Drawing uses smooth interpolation (`smoothening=7`) for fluid lines
- Virtual mouse maps hand position to screen coordinates using `numpy.interp`
- Click is triggered when thumb-to-index distance < 30 pixels (with 1-second cooldown)

### Face Mesh + Blink Detection (MediaPipe FaceMesh)
- Tracks 478 facial landmarks with `refine_landmarks=True`
- Eye Aspect Ratio (EAR) = `vertical diameter / horizontal diameter` per eye
- When average EAR < 0.20 → eye is considered closed → blink detected on reopen
- Tracks total blink count and last blink duration in seconds

### Virtual Drawing Canvas
- A separate `numpy` canvas layer sits over the webcam frame
- Drawing strokes are rendered on the canvas, then merged back onto the frame using `bitwise_AND` + `bitwise_OR`
- Eraser mode uses a larger brush thickness (45px vs 8px) with black color

---

## Project Structure

```
Face_Hand_Detection/
└── main.py     # Complete AI Vision System — all detection, drawing, mouse, and blink logic
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Hand Detection & Tracking | MediaPipe Hands (21 landmarks) |
| Face Detection & Blink | MediaPipe FaceMesh (478 landmarks) |
| Video & Drawing | OpenCV (cv2) |
| Virtual Mouse | PyAutoGUI |
| Coordinate Mapping | NumPy |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/BRIJESHTHEPOWER/-Face_Hand_detector-.git
cd -Face_Hand_detector-
```

### 2. Install dependencies

```bash
pip install opencv-python mediapipe numpy pyautogui
```

### 3. Run the app

```bash
python main.py
```

A fullscreen window titled **"AI Vision System"** will open using your default webcam.
Press **ESC** to exit.

---

## Controls Summary

| Action | How |
|--------|-----|
| Draw | Raise index finger only |
| Select color | Raise index + middle, point at toolbar (top of screen) |
| Erase | Select black from toolbar |
| Move mouse | Raise index + middle + ring fingers |
| Click | Pinch thumb to index while in mouse mode |
| Clear canvas | Make a fist |
| Exit | Press `ESC` |

---

## Blink Detection Display

| Label | Description |
|-------|-------------|
| `Blinks` | Total blink count since app started |
| `Blink Time` | Duration of the last blink in seconds |

---

## Requirements

```
opencv-python
mediapipe
numpy
pyautogui
```

---

## License

This project is open-source and available under the [MIT License](LICENSE).
