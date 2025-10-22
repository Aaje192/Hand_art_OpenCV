import cv2
import mediapipe as mp
import numpy as np

# ---------------- Webcam ----------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# ---------------- Mediapipe Hands ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ---------------- Canvas ----------------
canvas = None
prev_x, prev_y = None, None

# ---------------- Colors ----------------
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)]  # Blue, Green, Red, Black(eraser)
color_index = 0
brush_thickness = 5
eraser_thickness = 50

# ---------------- Instructions ----------------
print("Press keys to control:")
print("'c' → clear canvas")
print("'b' → blue brush")
print("'g' → green brush")
print("'r' → red brush")
print("'e' → eraser")
print("ESC → exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            h, w, _ = frame.shape
            x = int(handLms.landmark[8].x * w)
            y = int(handLms.landmark[8].y * h)

            if prev_x is not None and prev_y is not None:
                if colors[color_index] == (0, 0, 0):
                    cv2.line(canvas, (prev_x, prev_y), (x, y), colors[color_index], eraser_thickness)
                else:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), colors[color_index], brush_thickness)
            prev_x, prev_y = x, y
    else:
        prev_x, prev_y = None, None

    frame = cv2.add(frame, canvas)
    cv2.imshow("Finger Painter", frame)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break
    elif key == ord('c'):  # Clear canvas
        canvas = np.zeros_like(frame)
    elif key == ord('b'):
        color_index = 0
    elif key == ord('g'):
        color_index = 1
    elif key == ord('r'):
        color_index = 2
    elif key == ord('e'):
        color_index = 3  # Eraser

cap.release()
cv2.destroyAllWindows()
