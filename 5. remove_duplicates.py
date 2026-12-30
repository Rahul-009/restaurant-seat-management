import cv2
from ultralytics import YOLO
from utils.duplicates import remove_duplicates

VIDEO_PATH = "C:\\Users\\OMEN\\Desktop\\restaurant_cv_project\\videos\\Cctv-Resturant-Demo.mp4"
DISPLAY_SIZE = (960, 540)

PERSON_CLASS_ID = 0
CONFIDENCE = 0.3

model = YOLO("models/yolo11l.pt")

cap = cv2.VideoCapture(VIDEO_PATH)
while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, 
                    classes = [PERSON_CLASS_ID],
                    conf = CONFIDENCE,
                    verbose=False)
    result = results[0]
    people = remove_duplicates(result.boxes)

    # red = all detection | with duplicate
    # green = without duplicate
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    for box in people:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    people_count = len(people)  # count boxes = count object

    # show the count at the top
    cv2.rectangle(frame, (10, 10), (250, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"People: {people_count}", (20, 46), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    
    cv2.imshow("People Detection (press Q to quit)", cv2.resize(frame, DISPLAY_SIZE))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()