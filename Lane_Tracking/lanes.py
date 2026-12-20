import cv2
import numpy as np

WHITE_LOW, WHITE_HIGH = (0, 0, 200), (179, 40, 255)
YELLOW_LOW, YELLOW_HIGH = (15, 80, 100), (35, 255, 255)

CANNY_LOW, CANNY_HIGH = 50, 150

HOUGH_RHO = 2
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 40
HOUGH_MIN_LENGTH = 40
HOUGH_MAX_GAP = 100

MIN_SLOPE = 0.5

def lane_color_mask(frame):
    """Keep only white and yellow pixel. Returns a black and white image"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, WHITE_LOW, WHITE_HIGH)
    yellow = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH)
    return cv2.bitwise_or(white, yellow)

def region_mask(img, pts):
    """Black out everything outside the trapezoid. Same size, same coordinates."""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return cv2.bitwise_and(img, img, mask=mask)

def find_lines(binary):
    """Edges + probabilistic Hough. Returns an array of segments [[x1,y1,x2,y2]], or None."""
    blurred = cv2.GaussianBlur(binary, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    return cv2.HoughLinesP(edges, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESHOLD, minLineLength=HOUGH_MIN_LENGTH, maxLineGap=HOUGH_MAX_GAP)


def average_lanes(lines, y_bottom, y_top):
    """
    Split segments into left/right by slope, average each side into one line,
    and extend it from y_bottom to y_top.
    Image y grows DOWNWARD, so the left lane has NEGATIVE slope, right lane POSITIVE.
    Returns (left_line, right_line); each is (x1, y1, x2, y2) or None.
    """
    if lines is None:
        return None, None

    left, right = [], []
    # reshape works whether OpenCV returns shape (N, 1, 4) or (N, 4)
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x1 == x2:                      # vertical: slope undefined, skip
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < MIN_SLOPE:        # too flat to be a lane
            continue
        intercept = y1 - slope * x1
        (left if slope < 0 else right).append((slope, intercept))

    def make_line(params):
        if not params:
            return None
        slope, intercept = np.mean(params, axis=0)
        # x = (y - b) / m
        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)
        return x_bottom, y_bottom, x_top, y_top

    return make_line(left), make_line(right)