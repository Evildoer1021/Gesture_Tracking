import cv2
import numpy as np
from lanes import lane_color_mask, region_mask, find_lines, average_lanes

#read a mp4 of a road
VIDEO_PATH = "DrivingDashingTest.mp4"
video = cv2.VideoCapture(VIDEO_PATH)


DEBUG = False

while True:
    success, frame = video.read()

    if not success:
        break

    h, w = frame.shape[:2]

    HOOD_Y = 0.55  # fraction of height where the hood starts
    TOP_Y = 0.35  # how far up the road to look

    pts = np.array(
        [
            [int(0.10 * w), int(HOOD_Y * h)],  # bottom-left
            [int(0.38 * w), int(TOP_Y * h)],  # top-left
            [int(0.52 * w), int(TOP_Y * h)],  # top-right
            [int(0.75 * w), int(HOOD_Y * h)],  # bottom-right
        ], dtype=np.int32
    )

    color = lane_color_mask(frame)
    roi = region_mask(color, pts)
    lines = find_lines(roi)
    left, right = average_lanes(lines, y_bottom=int(HOOD_Y * h), y_top=int(TOP_Y * h))


    output = frame.copy()
    for lane in (left, right):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(output, (x1, y1), (x2, y2), (0, 0, 255), 8)



    cv2.imshow("Lanes", output)
    if DEBUG:
        cv2.imshow("Color mask", color)
        cv2.imshow("ROI", roi)

    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

