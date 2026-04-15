import cv2
import numpy as np

# COCO classes we care about — mapped to our 5 categories
CLASS_MAP = {
    0:  ("person",      "Pedestrian",  (0, 255, 0)),
    1:  ("bicycle",     "Cyclist",     (255, 165, 0)),
    2:  ("car",         "Vehicle",     (0, 0, 255)),
    3:  ("motorcycle",  "Cyclist",     (255, 100, 0)),
    5:  ("bus",         "Vehicle",     (0, 0, 200)),
    7:  ("truck",       "Vehicle",     (0, 0, 180)),
    9:  ("traffic light", "Obstacle",  (0, 255, 255)),
    11: ("stop sign",   "Obstacle",    (0, 200, 255)),
    56: ("chair",       "Obstacle",    (128, 128, 0)),   # proxy for road debris
}

TARGET_CLASSES = set(CLASS_MAP.keys())

def get_label(cls_id):
    if cls_id in CLASS_MAP:
        return CLASS_MAP[cls_id]
    return (str(cls_id), "Unknown", (200, 200, 200))

def draw_box(frame, x1, y1, x2, y2, track_id, label, category, color, conf):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"ID:{track_id} {category} ({conf:.2f})"
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
    cv2.rectangle(frame, (x1, y1 - 22), (x1 + text_size[0] + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

def draw_stats(frame, counts):
    y = 30
    cv2.rectangle(frame, (5, 5), (260, 160), (0, 0, 0), -1)
    cv2.putText(frame, "DETECTION STATS", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    y += 28
    for cat, cnt in counts.items():
        cv2.putText(frame, f"  {cat}: {cnt}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        y += 24

def traffic_intensity(vehicle_count):
    if vehicle_count < 5:
        return "Smooth", (0, 200, 0)
    elif vehicle_count < 15:
        return "Moderate", (0, 165, 255)
    else:
        return "Heavy", (0, 0, 255)