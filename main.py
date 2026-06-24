import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import time

# ==================================
# SETTINGS
# ==================================

pyautogui.FAILSAFE = False

CAM_W = 1280
CAM_H = 720

screen_w, screen_h = pyautogui.size()

# ==================================
# MEDIAPIPE
# ==================================

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.85,
    min_tracking_confidence=0.85
)

face_mesh = mp_face.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==================================
# CAMERA
# ==================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

# ==================================
# DRAWING VARIABLES
# ==================================

canvas = None

draw_color = (0, 0, 255)

brush_thickness = 8
eraser_thickness = 45

xp, yp = 0, 0

# ==================================
# VIRTUAL MOUSE
# ==================================

smoothening = 7

prev_x = 0
prev_y = 0

click_time = 0

# ==================================
# BLINK DETECTION
# ==================================

LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]

blink_count = 0
blink_duration = 0

eye_closed = False
blink_start_time = 0

# ==================================
# FPS
# ==================================

prev_time = 0

# ==================================
# FUNCTIONS
# ==================================

def distance(p1, p2):

    return math.hypot(
        p2[0] - p1[0],
        p2[1] - p1[1]
    )


def eye_ratio(points):

    horizontal = distance(
        points[0],
        points[3]
    )

    vertical = (
        distance(points[1], points[5]) +
        distance(points[2], points[4])
    ) / 2

    return vertical / horizontal


def fingers_up(lm):

    fingers = []

    fingers.append(
        1 if lm[4][0] > lm[3][0] else 0
    )

    fingers.append(
        1 if lm[8][1] < lm[6][1] else 0
    )

    fingers.append(
        1 if lm[12][1] < lm[10][1] else 0
    )

    fingers.append(
        1 if lm[16][1] < lm[14][1] else 0
    )

    fingers.append(
        1 if lm[20][1] < lm[18][1] else 0
    )

    return fingers


# ==================================
# WINDOW
# ==================================

cv2.namedWindow(
    "AI Vision System",
    cv2.WND_PROP_FULLSCREEN
)

cv2.setWindowProperty(
    "AI Vision System",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ==================================
# MAIN LOOP
# ==================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    hand_results = hands.process(rgb)
    face_results = face_mesh.process(rgb)

    # ==================================
    # TOOLBAR
    # ==================================

    toolbar_height = 120

    cv2.rectangle(
        frame,
        (0,0),
        (150,toolbar_height),
        (0,0,255),
        -1
    )

    cv2.rectangle(
        frame,
        (150,0),
        (300,toolbar_height),
        (0,255,0),
        -1
    )

    cv2.rectangle(
        frame,
        (300,0),
        (450,toolbar_height),
        (255,0,0),
        -1
    )

    cv2.rectangle(
        frame,
        (450,0),
        (600,toolbar_height),
        (0,0,0),
        -1
    )

    cv2.putText(
        frame,
        "RED",
        (40,70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,255),
        3
    )

    cv2.putText(
        frame,
        "GREEN",
        (160,70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,255),
        3
    )

    cv2.putText(
        frame,
        "BLUE",
        (340,70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,255),
        3
    )

    cv2.putText(
        frame,
        "ERASE",
        (470,70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,255),
        3
    )

    # ==================================
    # CURRENT COLOR
    # ==================================

    cv2.rectangle(
        frame,
        (w-90,20),
        (w-20,90),
        draw_color,
        -1
    )
        # ==================================
    # FACE DETECTION + BLINK
    # ==================================

    if face_results.multi_face_landmarks:

        face = face_results.multi_face_landmarks[0]

        left_eye = []
        right_eye = []

        for idx in LEFT_EYE:

            x = int(
                face.landmark[idx].x * w
            )

            y = int(
                face.landmark[idx].y * h
            )

            left_eye.append((x,y))

            cv2.circle(
                frame,
                (x,y),
                2,
                (0,255,0),
                -1
            )

        for idx in RIGHT_EYE:

            x = int(
                face.landmark[idx].x * w
            )

            y = int(
                face.landmark[idx].y * h
            )

            right_eye.append((x,y))

            cv2.circle(
                frame,
                (x,y),
                2,
                (0,255,0),
                -1
            )

        left_ratio = eye_ratio(left_eye)
        right_ratio = eye_ratio(right_eye)

        avg_ratio = (
            left_ratio +
            right_ratio
        ) / 2

        if avg_ratio < 0.20:

            if not eye_closed:

                blink_start_time = time.time()
                eye_closed = True

        else:

            if eye_closed:

                blink_duration = (
                    time.time()
                    - blink_start_time
                )

                blink_count += 1

                eye_closed = False

        cv2.putText(
            frame,
            f"Blinks : {blink_count}",
            (20,160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,255),
            2
        )

        cv2.putText(
            frame,
            f"Blink Time : {blink_duration:.2f}s",
            (20,200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,255),
            2
        )

    # ==================================
    # HAND DETECTION
    # ==================================

    if hand_results.multi_hand_landmarks:

        hand = hand_results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        lm = []

        for landmark in hand.landmark:

            cx = int(
                landmark.x * w
            )

            cy = int(
                landmark.y * h
            )

            lm.append((cx,cy))

        x1, y1 = lm[8]
        x2, y2 = lm[12]

        fingers = fingers_up(lm)

        gesture = "NONE"

        # ==================================
        # COLOR SELECTION
        # INDEX + MIDDLE
        # ==================================

        if fingers == [0,1,1,0,0]:

            gesture = "SELECT"

            xp, yp = 0, 0

            cv2.rectangle(
                frame,
                (x1,y1-25),
                (x2,y2+25),
                (255,0,255),
                cv2.FILLED
            )

            if y1 < 120:

                if x1 < 150:
                    draw_color = (0,0,255)

                elif x1 < 300:
                    draw_color = (0,255,0)

                elif x1 < 450:
                    draw_color = (255,0,0)

                elif x1 < 600:
                    draw_color = (0,0,0)

        # ==================================
        # DRAW MODE
        # INDEX ONLY
        # ==================================

        elif fingers == [0,1,0,0,0]:

            gesture = "DRAW"

            cv2.circle(
                frame,
                (x1,y1),
                10,
                draw_color,
                cv2.FILLED
            )

            if xp == 0 and yp == 0:

                xp, yp = x1, y1

            cx = xp + (
                x1 - xp
            ) // smoothening

            cy = yp + (
                y1 - yp
            ) // smoothening

            thickness = brush_thickness

            if draw_color == (0,0,0):

                thickness = eraser_thickness

            cv2.line(
                canvas,
                (xp,yp),
                (cx,cy),
                draw_color,
                thickness
            )

            xp, yp = cx, cy

        # ==================================
        # VIRTUAL MOUSE
        # 3 FINGERS
        # ==================================

        elif fingers == [0,1,1,1,0]:

            gesture = "MOUSE"

            frameR = 100

            cv2.rectangle(
                frame,
                (frameR,frameR),
                (w-frameR,h-frameR),
                (255,0,255),
                2
            )

            screen_x = np.interp(
                x1,
                (frameR,w-frameR),
                (0,screen_w)
            )

            screen_y = np.interp(
                y1,
                (frameR,h-frameR),
                (0,screen_h)
            )

            curr_x = prev_x + (
                screen_x-prev_x
            ) / smoothening

            curr_y = prev_y + (
                screen_y-prev_y
            ) / smoothening

            pyautogui.moveTo(
                curr_x,
                curr_y
            )

            prev_x = curr_x
            prev_y = curr_y

            # CLICK

            thumb_index = distance(
                lm[4],
                lm[8]
            )

            now = time.time()

            if thumb_index < 30:

                if now-click_time > 1:

                    pyautogui.click()

                    click_time = now

                    gesture = "CLICK"

        # ==================================
        # CLEAR SCREEN
        # FIST
        # ==================================

        elif fingers == [0,0,0,0,0]:

            gesture = "CLEAR"

            canvas = np.zeros_like(frame)

        cv2.putText(
            frame,
            f"Gesture : {gesture}",
            (20,250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255,0,255),
            2
        )

    # ==================================
    # MERGE DRAWING
    # ==================================

    gray = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2GRAY
    )

    _, inv = cv2.threshold(
        gray,
        50,
        255,
        cv2.THRESH_BINARY_INV
    )

    inv = cv2.cvtColor(
        inv,
        cv2.COLOR_GRAY2BGR
    )

    frame = cv2.bitwise_and(
        frame,
        inv
    )

    frame = cv2.bitwise_or(
        frame,
        canvas
    )

    # ==================================
    # FPS
    # ==================================

    current_time = time.time()

    fps = int(
        1 / (current_time-prev_time)
    ) if current_time-prev_time != 0 else 0

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS : {fps}",
        (20,300),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.imshow(
        "AI Vision System",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()