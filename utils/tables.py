import numpy as np
import cv2

TINT = 0.4 # opacity

def people_at_table(points, centers):
    polygon = np.array(points, np.int32)
    return sum(cv2.pointPolygonTest(polygon, center, False) >= 0 for center in centers)

def draw_table_tops(frame, table_tops, colors):
    overlay = frame.copy()
    for name, points in table_tops.items():
        table_top = np.array(points, np.int32)
        cv2.fillPoly(overlay, [table_top], colors[name])
        cv2.polylines(overlay, [table_top], True, colors[name], 2)

    return cv2.addWeighted(overlay, TINT, frame, 1 - TINT, 0)