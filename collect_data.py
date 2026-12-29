import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os

GESTURES = ["fist", "thumbs_up", "one", "two", "three", "four", "five"]
SAMPLES_PER_GESTURE = 100
OUTPUT_FILE = "gesture_data.csv"

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud_text(frame, text, org, scale=1.0, thickness=2):
    """Draw legible HUD text that stays readable on any background.

    A dark translucent panel sits behind the text and the glyphs carry a
    black outline, so the overlay holds contrast against bright, dark, or
    busy camera scenes alike.
    """
    x, y = org
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = 8

    panel = frame.copy()
    cv2.rectangle(
        panel,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(panel, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, text, (x, y), FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)


base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, min_hand_detection_confidence=0.7)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(1)

file_exists = os.path.isfile(OUTPUT_FILE)

csvfile = open(OUTPUT_FILE, 'a', newline='')
writer = csv.writer(csvfile)

if not file_exists:
    header = ["label"] + [f"{coord}{i}" for i in range(21) for coord in ['x', 'y']]
    writer.writerow(header)


for gesture in GESTURES:
    input(f"\nGet ready for '{gesture}'. Press Enter when ready...")

    count = 0
    while count < SAMPLES_PER_GESTURE:
        ret, frame = cap.read()
        if not ret:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = detector.detect(mp_image)

        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            row = [gesture]
            for lm in landmarks:
                row.append(lm.x)
                row.append(lm.y)
            writer.writerow(row)
            count += 1

        draw_hud_text(frame, f"{gesture}: {count}/{SAMPLES_PER_GESTURE}", (10, 40))
        cv2.imshow('Collecting Data', frame)
        cv2.waitKey(1)

    print(f"Done collecting '{gesture}'.")

csvfile.close()
cap.release()
cv2.destroyAllWindows()
print("Data collection complete. Saved to", OUTPUT_FILE)