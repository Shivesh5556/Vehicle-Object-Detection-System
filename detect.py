import cv2
import argparse
import time
import numpy as np
from ultralytics import YOLO

from utils import CLASS_MAP, TARGET_CLASSES, get_label, draw_box, draw_stats, traffic_intensity
from tracker import SimpleTracker
from sensor_fusion import SensorFusion

def run(source, model_path, conf_thresh, save_output, show):
    model  = YOLO(model_path)
    tracker = SimpleTracker(max_age=15, iou_thresh=0.3)
    fusion  = SensorFusion()

    # ── source setup ──────────────────────────────────────────────
    is_webcam = (source == "0" or source == 0)
    if is_webcam:
        cap = cv2.VideoCapture(0)
        print("[INFO] Using webcam …")
    else:
        cap = cv2.VideoCapture(source)
        print(f"[INFO] Processing: {source}")

    if not cap.isOpened():
        raise IOError(f"Cannot open source: {source}")

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_output:
        out_path = "output_detection.mp4"
        writer = cv2.VideoWriter(out_path,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps_src, (w, h))
        print(f"[INFO] Saving output to {out_path}")

    frame_idx = 0
    t_start   = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # ── YOLOv8 inference ──────────────────────────────────────
        results = model(frame, verbose=False)[0]

        raw_dets = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in TARGET_CLASSES:
                continue
            conf = float(box.conf[0])
            if conf < conf_thresh:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            raw_dets.append((x1, y1, x2, y2, cls_id, conf))

        # ── sensor fusion (simulated) ──────────────────────────────
        sensor_hits = fusion.simulate_sensor_detections(raw_dets)
        fused_dets  = fusion.fuse(raw_dets, sensor_hits)   # adds 'confirmed' bool

        # ── multi-object tracking ──────────────────────────────────
        tracked = tracker.update([(d[0],d[1],d[2],d[3],d[4],d[5]) for d in fused_dets])
        # re-attach confirmed flag by matching on position
        confirmed_map = {(d[0],d[1],d[2],d[3]): d[6] for d in fused_dets}

        # ── draw & count ───────────────────────────────────────────
        counts = {"Pedestrian": 0, "Vehicle": 0, "Cyclist": 0, "Obstacle": 0}

        for (x1, y1, x2, y2, tid, cls_id, conf) in tracked:
            raw_name, category, color = get_label(cls_id)
            confirmed = confirmed_map.get((x1, y1, x2, y2), False)

            # Sensor-confirmed → thicker border signal via brighter color
            if confirmed:
                draw_color = tuple(min(255, c + 60) for c in color)
            else:
                draw_color = color

            draw_box(frame, x1, y1, x2, y2, tid, raw_name, category, draw_color, conf)

            # Small sensor-confirmed badge
            if confirmed:
                cv2.putText(frame, "✓", (x2 - 18, y1 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if category in counts:
                counts[category] += 1

        # ── stats overlay ──────────────────────────────────────────
        draw_stats(frame, counts)

        intensity, i_color = traffic_intensity(counts["Vehicle"])
        cv2.putText(frame, f"Traffic: {intensity}", (10, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, i_color, 2)

        elapsed = time.time() - t_start
        fps_live = frame_idx / elapsed
        cv2.putText(frame, f"FPS: {fps_live:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        if writer:
            writer.write(frame)

        if show:
            cv2.imshow("Vehicle Detection System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Quit.")
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. Processed {frame_idx} frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vehicle Object Detection System")
    parser.add_argument("--source",  default="0",
                        help="Input: '0' for webcam, path to image/video file")
    parser.add_argument("--model",   default="yolov8n.pt",
                        help="YOLOv8 model weights (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--conf",    type=float, default=0.35,
                        help="Confidence threshold (default 0.35)")
    parser.add_argument("--save",    action="store_true",
                        help="Save output video")
    parser.add_argument("--no-show", action="store_true",
                        help="Disable display window (useful on servers)")
    args = parser.parse_args()

    run(
        source     = args.source,
        model_path = args.model,
        conf_thresh= args.conf,
        save_output= args.save,
        show       = not args.no_show
    )