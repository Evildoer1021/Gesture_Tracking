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
#adjusted using calibrate print
THRESHOLDS = {
    "thumb":  0.27,
    "index":  1.25,
    "middle": 1.25,
    "ring":   1.25,
    "pinky":  1.25,
}

# Each gesture = which fingers are CURLED: (thumb, index, middle, ring, pinky)
GESTURES = {
    (True,  True,  True,  True,  True):  "Fist",
    (True,  False, True,  True,  True):  "Pointing",
    (True,  False, False, True,  True):  "Peace",
    (False, False, False, False, False): "Stop",
    (False, True,  True,  True,  True):  "Thumbs up",
    (False, False, True,  True,  False): "Rock on",
    (False, False, False,  True,  True):  "Gun",
    (True,  True,  True,  True,  False): "Pinky promise",
    (True,  True,  False,  True,  True): "No-No",
    (True,  False,  False,  False,  True): "Three",
    (True, False, False, False, False): "Four",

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
    if finger == "thumb":
        return thumb_ratio(hand)
    base, tip = FINGER_LENGTH[finger]
    palm = dist(hand[base], hand[WRIST])
    if palm == 0:  # avoid dividing by zero on a bad frame
        return 0.0
    return dist(hand[tip], hand[WRIST]) / dist(hand[base], hand[WRIST])

def thumb_ratio(hand):
    """
    Thumb: closest distance from thumb tip to any other finger's base, / palm size.
    The thumb finger is also unable to cross the base so finger ratio is inaccurate.
    """
    tip = hand[4]
    palm = dist(hand[9], hand[WRIST])
    if palm == 0:
        return 0.0
    closest = min(dist(tip, hand[b]) for b in FINGER_BASES if b != 1)
    return closest / palm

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
    """Calibration: print every finger's ratio so you can pick thresholds.
    Hold each finger straight, then curled, and write down the ranges."""
    print("  ".join(f"{f}:{finger_ratio(hand, f):.2f}" for f in FINGER_LENGTH))
