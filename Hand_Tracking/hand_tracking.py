import cv2
import time
import mediapipe as mp
from gesture_conditions import recognize, calibrate_print

video = cv2.VideoCapture(0) # use the webcam

vision = mp.tasks.vision
BaseOptions = mp.tasks.BaseOptions

model = BaseOptions(model_asset_path ="hand_landmarker.task")

mode = vision.RunningMode.VIDEO
options = vision.HandLandmarkerOptions(base_options=model, running_mode=mode, num_hands=2)

detector = vision.HandLandmarker.create_from_options(options)

CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # index
        (5, 9), (9, 10), (10, 11), (11, 12),  # middle
        (9, 13), (13, 14), (14, 15), (15, 16),  # ringq
        (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
        (0, 17),  # palm edge
    ]

while True:

    success, frame  = video.read()
    h, w, _ = frame.shape

    RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=RGB_frame)

    timestamp = int(time.time() * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    print(result.hand_landmarks)

    for hand in result.hand_landmarks:
        for point in hand:
            px, py = int(point.x * w), int(point.y * h)
            cv2.circle(frame, (px, py), 8, (255, 0, 0), -1)
        for a, b in CONNECTIONS:
            first = hand[a]
            second = hand[b]
            p1 = (int(first.x * w), int(first.y * h))
            p2 = (int(second.x * w), int(second.y * h))
            cv2.line(frame, p1, p2, (255, 255, 255), 2)

        count, name = recognize(hand)

        wrist = hand[0]
        x, y = int(wrist.x * w), int(wrist.y * h)
        cv2.putText(frame, f"{name} ({count})", (x, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        calibrate_print(hand)

    if not success:
        break

    cv2.imshow('Video', frame)
    cv2.waitKey(1)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break