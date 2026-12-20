import cv2
import numpy as np

#read a mp4 of a road
cap = cv2.VideoCapture("DrivingDashingTest.mp4")

pts = np.array([[2600, 700], [1440, 700], [700, 1200], [3136, 1200]], dtype=np.int32)


while True:
    success, frame = cap.read()

    if not success:
        break
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    roi = cv2.bitwise_and(frame, frame, mask=mask)
    cv2.imshow("ROI", roi)
    #cv2.imshow("Video", frame) #the window is called video, but an image is read multiple times over a sec
    cv2.waitKey(1) # 1 ms

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
