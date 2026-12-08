"""
Rule-based pose labels from YOLO pose keypoints (COCO 17-point skeleton).

The pose model only gives joint positions; these rules turn them into labels:
  body:  "standing", "sitting", "lying" or "unknown"
  hands: "left", "right", "both" or None   (hand(s) raised above the shoulders)

Distances are measured relative to the person's torso length (mid-shoulders to mid-hips),
so the rules work whether someone is near or far from the camera. Angles are measured in
the image, so a camera looking steeply down makes people look foreshortened; if labels are
wrong on your footage, tune the thresholds below.

"left"/"right" are the PERSON's left and right, not the image's.
"""

import math

# COCO keypoint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# ---- thresholds (tune these) ----------------------------------------------------------
LYING_TORSO_ANGLE = 60   # torso tilted more than this many degrees from upright -> lying
STAND_THIGH_ANGLE = 35   # thigh within this many degrees of straight down ...
STAND_THIGH_RATIO = 0.6  # ... and at least this long (x torso length) -> standing
SIT_THIGH_ANGLE = 55     # thigh more than this from straight down -> sitting (side view)
SIT_THIGH_RATIO = 0.45   # thigh shorter than this (x torso) -> sitting (knees toward camera)
HAND_UP_MARGIN = 0.15    # wrist at least this far (x torso) above its shoulder -> raised
MIN_TORSO_PX = 10        # torso smaller than this many pixels: too small to judge
# ----------------------------------------------------------------------------------------


def _mid(a, b):
    """Midpoint of the points that are visible (None = not visible)."""
    pts = [p for p in (a, b) if p is not None]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _angle_from_down(a, b):
    """Degrees between the line a->b and straight down in the image.
    0 = b directly below a, 90 = level, 180 = b directly above a."""
    return math.degrees(math.atan2(abs(b[0] - a[0]), b[1] - a[1]))


def _legs(p, torso):
    """'standing' / 'sitting' / 'unknown' from the thighs (hip -> knee)."""
    angles, ratios = [], []
    for hip_i, knee_i in ((L_HIP, L_KNEE), (R_HIP, R_KNEE)):
        hip, knee = p(hip_i), p(knee_i)
        if hip is not None and knee is not None:
            angles.append(_angle_from_down(hip, knee))
            ratios.append(math.dist(hip, knee) / torso)
    if not angles:
        return "unknown"
    angle = sum(angles) / len(angles)
    ratio = sum(ratios) / len(ratios)
    if angle > SIT_THIGH_ANGLE or ratio < SIT_THIGH_RATIO:
        return "sitting"  # thighs level (side view) or pointing at the camera (short)
    if angle < STAND_THIGH_ANGLE and ratio > STAND_THIGH_RATIO:
        return "standing"  # thighs long and pointing down
    return "unknown"  # in between: don't guess


def _hands(p, torso):
    """Which hands are raised above their shoulder: 'left', 'right', 'both' or None."""
    raised = []
    for side, sh_i, wr_i in (("left", L_SHOULDER, L_WRIST), ("right", R_SHOULDER, R_WRIST)):
        shoulder, wrist = p(sh_i), p(wr_i)
        if shoulder is not None and wrist is not None:
            if wrist[1] < shoulder[1] - HAND_UP_MARGIN * torso:  # smaller y = higher
                raised.append(side)
    if len(raised) == 2:
        return "both"
    return raised[0] if raised else None


def classify(kxy, kcf, box, min_conf=0.5):
    """Pose of one person.

    kxy: 17 [x, y] keypoints, kcf: 17 confidences, box: [x1, y1, x2, y2] (currently unused,
    kept so other rules can use the box).
    Returns {"body": ..., "hands": ...}.
    """
    def p(i):
        return kxy[i] if kcf[i] >= min_conf else None

    l_sh, r_sh = p(L_SHOULDER), p(R_SHOULDER)
    shoulder = _mid(l_sh, r_sh)
    hip = _mid(p(L_HIP), p(R_HIP))

    if shoulder is None or hip is None:
        # Torso not fully visible (cut off by the frame, behind furniture): body pose can't
        # be judged (the box shape alone is too unreliable). A raised hand still can be,
        # using shoulder width as the size reference (~0.8 x torso length).
        hands = None
        if l_sh is not None and r_sh is not None:
            width = math.dist(l_sh, r_sh)
            if width >= MIN_TORSO_PX:
                hands = _hands(p, width / 0.8)
        return {"body": "unknown", "hands": hands}

    torso = math.dist(shoulder, hip)
    if torso < MIN_TORSO_PX:
        return {"body": "unknown", "hands": None}

    tilt = _angle_from_down(shoulder, hip)  # 0 = upright, 90 = horizontal
    if min(tilt, 180 - tilt) > LYING_TORSO_ANGLE:
        return {"body": "lying", "hands": None}  # "hand up" is meaningless lying down

    return {"body": _legs(p, torso), "hands": _hands(p, torso)}


def classify_all(res, min_conf=0.5):
    """One pose per detected person in a YOLO result (None each if not a pose model)."""
    boxes = res.boxes.xyxy.tolist()
    kps = res.keypoints
    if kps is None or kps.conf is None:
        return [None] * len(boxes)
    kxy, kcf = kps.xy.tolist(), kps.conf.tolist()
    return [classify(kxy[i], kcf[i], boxes[i], min_conf) for i in range(len(boxes))]


def label(pose):
    """Short text, e.g. 'standing', 'sitting, left hand up', 'both hands up'."""
    if pose is None:
        return ""
    parts = [] if pose["body"] == "unknown" else [pose["body"]]
    if pose["hands"] == "both":
        parts.append("both hands up")
    elif pose["hands"]:
        parts.append(f"{pose['hands']} hand up")
    return ", ".join(parts) or "unknown"
