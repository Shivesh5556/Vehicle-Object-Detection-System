import numpy as np

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return interArea / float(areaA + areaB - interArea)

class SimpleTracker:
    def __init__(self, max_age=10, iou_thresh=0.3):
        self.tracks = {}       # id -> {box, age, cls}
        self.next_id = 1
        self.max_age = max_age
        self.iou_thresh = iou_thresh

    def update(self, detections):
        """
        detections: list of (x1,y1,x2,y2, cls_id, conf)
        returns:    list of (x1,y1,x2,y2, track_id, cls_id, conf)
        """
        # Age all existing tracks
        for tid in list(self.tracks):
            self.tracks[tid]['age'] += 1
            if self.tracks[tid]['age'] > self.max_age:
                del self.tracks[tid]

        matched_tids = set()
        results = []

        for det in detections:
            x1, y1, x2, y2, cls_id, conf = det
            det_box = (x1, y1, x2, y2)
            best_iou, best_tid = 0, None

            for tid, tr in self.tracks.items():
                if tid in matched_tids:
                    continue
                score = iou(det_box, tr['box'])
                if score > best_iou:
                    best_iou, best_tid = score, tid

            if best_iou >= self.iou_thresh and best_tid is not None:
                self.tracks[best_tid]['box'] = det_box
                self.tracks[best_tid]['age'] = 0
                matched_tids.add(best_tid)
                results.append((x1, y1, x2, y2, best_tid, cls_id, conf))
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'box': det_box, 'age': 0, 'cls': cls_id}
                results.append((x1, y1, x2, y2, tid, cls_id, conf))

        return results