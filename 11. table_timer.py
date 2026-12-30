# count of people flickrs

# soultion 1: average last 10 
# solution 2: lock count for certain time | better

import sys
sys.path.append(".")

import json
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO
from utils.duplicates import remove_duplicates
from utils.standing_filter import remove_standing
from utils.locked_count import update_locked_count
from utils.tables import draw_table_tops, people_at_table

VIDEO_PATH = "C:\\Users\\OMEN\\Desktop\\restaurant_cv_project\\videos\\Cctv-Resturant-Demo.mp4"
TABLES_PATH = "tables.json"
TABLE_TOPS_PATH = "table_tops.json"
DISPLAY_SIZE = (960, 540)
WINDOW = "Select table points"
PERSON_CLASS_ID = 0
CONFIDENCE = 0.3
POSE_CONFIDENCE = 0.3
RED = (0, 0, 255)
GREEN = (0, 255, 0)
SEATS_PER_TABLE = 4
OCCUPY_SECONDS = 1
FREE_SECONDS = 1
UP_SECONDS = 2
DOWN_SECONDS = 10

model = YOLO("models/yolo11m.pt")
pose_model = YOLO("models/yolo11s-pose.pt")

with open(TABLES_PATH) as f:
    tables = json.load(f)
with open(TABLE_TOPS_PATH) as f:
    table_tops = json.load(f)

cap = cv2.VideoCapture(VIDEO_PATH)

# video has fixed number of frames per second, so we can measure
fps = cap.get(cv2.CAP_PROP_FPS)
occupy_frames = OCCUPY_SECONDS * fps
free_frames = FREE_SECONDS * fps

# Two counters for every table
present_frames = {name: 0 for name in tables} # frames with someone at the table
empty_frames = {name: 0 for name in tables} # frames in a row with nobody at the table

up_frames = int(UP_SECONDS * fps)
down_frames = int(DOWN_SECONDS * fps)

recent_counts = {name: deque([0]*down_frames, maxlen = down_frames) for name in tables}
locked_count = {name: 0 for name in tables}

occupied_since = {name: None for name in tables}
frame_number = 0


while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model(frame, classes = [PERSON_CLASS_ID], conf=CONFIDENCE, verbose=False)[0]
    pose_result = pose_model(frame, conf=POSE_CONFIDENCE, verbose=False)[0]

    people = remove_standing(result.boxes, pose_result)
    people = remove_duplicates(people)

    # find center
    centers = []
    for box in people:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        center = ((x1+x2)//2, (y1+y2)//2)
        centers.append(center)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255))
        cv2.circle(frame, center, 5, (255, 255, 255), -1)

    colors = {}
    occupied_count = 0
    guests = {} 

    for name, points in tables.items():
        count = people_at_table(points, centers)
        if count > 0:
            present_frames[name] += 1
            empty_frames[name] = 0
        else:
            empty_frames[name] += 1

            if empty_frames[name] > free_frames:
                present_frames[name] = 0
                locked_count[name] = 0

        recent_counts[name].append(count)
        locked_count[name] = update_locked_count(locked_count[name], recent_counts[name], up_frames)

        if present_frames[name] >= occupy_frames:
            occupied_count += 1
            guests[name] = count
            colors[name] = RED

            if occupied_since[name] is None:
                occupied_since[name] = frame_number
        else:
            guests[name] = 0
            colors[name] = GREEN
            occupied_since[name] = None
            

    # Highlight every table top in its color. The area around the table is
    frame = draw_table_tops(frame, table_tops, colors)

    # Write each table's name in the middle of its table top
    for name, points in table_tops.items():
        if guests[name] == 0:
            continue
        x, y = np.array(points).mean(axis=0).astype(int)
        text = str(guests[name])
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 4)

        seconds = int((frame_number - occupied_since[name]) / fps)
        time_text = f"{seconds // 60} : {seconds % 60:02d}"
        (time_width, time_height), _ = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 4)

        gap = 6
        top = y - (text_height + gap + time_height) // 2
        cv2.putText(frame, text, (x-text_width//2, y+text_height//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
        cv2.putText(frame, time_text, (x-time_width//2, top+time_height//2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)

    total_guests = sum(guests.values())
    total_seats = SEATS_PER_TABLE * len(tables)

    cv2.rectangle(frame, (10, 10), (330, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"Occupied: {occupied_count} / {len(tables)}", (20, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imshow("Table occupancy (press Q to quit)", cv2.resize(frame, DISPLAY_SIZE))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
