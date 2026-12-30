THIGH_TO_TORSO = 0.4
KNEE_CONFINDENCE = 0.5
SAME_PERSON = 0.5

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14

def is_standing(keypoints):
    points = keypoints.xy[0].tolist()
    confidence = keypoints.conf[0].tolist()

    # knees hidden (usually under a table): we cannot say the person is
    if max(confidence[LEFT_KNEE], confidence[RIGHT_KNEE]) < KNEE_CONFINDENCE:
        return False

    shoulder_y = (points[LEFT_SHOULDER][1] + points[RIGHT_SHOULDER][1]) /2
    hip_y = (points[LEFT_HIP][1] + points[RIGHT_HIP][1]) / 2
    knee_y = (points[LEFT_KNEE][1] + points[RIGHT_KNEE][1]) /2

    torso = hip_y - shoulder_y
    thigh = knee_y - hip_y
    
    return torso > 0 and thigh > THIGH_TO_TORSO * torso

def shared_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    
    # 1. Find the coordinates of the intersection rectangle
    width = min(ax2, bx2) - max(ax1, bx1)
    height = min(ay2, by2) - max(ay1, by1)
    if width <= 0 or height <= 0:
        return 0  # the boxes do not touch

    shared = width * height
    total = (ax2-ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - shared
    return shared / total

def remove_standing(boxes, pose_result):
    standing = []
    for box, keypoints in zip(pose_result.boxes, pose_result.keypoints):
        if is_standing(keypoints):
            standing.append(box.xyxy[0].tolist())

    sitting = []
    for i, corners in enumerate(boxes.xyxy.tolist()):
        if not any(shared_area(corners, other) >= SAME_PERSON for other in standing):
            sitting.append(i)
    return boxes[sitting]