import cv2
import numpy as np

#read a mp4 of a road
cap = cv2.VideoCapture("DrivingDashingTest.mp4")

pts = np.array([[2240, 300], [1600, 300], [384, 1728], [3456, 1728]], dtype=np.int32)
pts = pts.reshape((-1, 1, 2))

while True:
    success, img = cap.read()

    if not success:
        break

    cv2.polylines(img, [pts], isClosed=True, color=(255, 0, 0), thickness=5)

    cv2.imshow("Video", img) #the window is called video, but an image is read multiple times over a sec
    cv2.waitKey(1) # 1 ms

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
