import math

WRIST  = 0
FINGERTIPS = [8, 12, 16, 20]
FINGER_BASES = [1, 5, 9, 13, 17]
JOINTS = [6, 10, 14, 18]
THUMB = [1, 2, 3, 4]
INDEX_FINGER = [5, 6, 7, 8]
MIDDLE_FINGER = [9, 10, 11, 12]
RING_FINGER = [13, 14, 15, 16]
PINKY_FINGER = [17, 18, 19, 20]

FINGER_LENGTH = {
    "thumb": (1, 4),
    "index": (5, 8),
    "middle": (9, 12),
    "ring": (13, 16),
    "pinky": (17, 20)
}

THRESHOLDS = {
    "thumb":  0.5,
    "index":  0.6,
    "middle": 0.6,
    "ring":   0.6,
    "pinky":  0.5,
}

# Each gesture = which fingers are CURLED: (thumb, index, middle, ring, pinky)
GESTURES = {
    (True,  True,  True,  True,  True):  "Fist",
    (True,  False, True,  True,  True):  "Pointing",
    (True,  False, False, True,  True):  "Peace",
    (False, False, False, False, False): "Stop",
    (False, True,  True,  True,  True):  "Thumbs up",
    (False, False, True,  True,  False): "Rock on",
}

def dist(p1, p2):
    """distance between two landmarks"""
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

"""
    A finger is CURLED when
        ratio = dist(base, tip) / dist(base, wrist)
    is BELOW that finger's threshold.

    Dividing by the palm length (base -> wrist) makes the rule scale-invariant:
    it works whether the hand is close to the camera or far away.

    Thresholds are NOT guessed. Run calibration mode (calibrate_print) while
    holding each finger straight vs. curled, then put each threshold in the gap.
"""

def finger_ratio(hand, finger):
    """finds the ratio of finger base to fingertip distance """
    base, tip = FINGER_LENGTH[finger]
    palm = dist(hand[base], hand[WRIST])
    if palm == 0:  # avoid dividing by zero on a bad frame
        return 0.0
    return dist(hand[base], hand[tip]) / palm

def fingers_curled(hand):
    """List of 5 True/False values in FINGER_LENGTH order. True = curled in."""
    return [finger_ratio(hand, f) < THRESHOLDS[f] for f in FINGER_LENGTH]

def recognize(hand):
    """Return (number of fingers UP, gesture name)."""
    curled = fingers_curled(hand)
    count = len(curled) - sum(curled)          # fingers up = 5 minus curled ones
    name = GESTURES.get(tuple(curled), "Unknown")
    return count, name

def calibrate_print(hand):
    """Calibration mode: print every finger's ratio so you can pick thresholds.
    Hold each finger straight, then curled, and write down the ranges."""
    print("  ".join(f"{f}:{finger_ratio(hand, f):.2f}" for f in FINGER_LENGTH))
