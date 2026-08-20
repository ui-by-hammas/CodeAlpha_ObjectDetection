"""
=====================================================================
TASK 4: OBJECT DETECTION AND TRACKING
CodeAlpha - Artificial Intelligence Internship
=====================================================================
Real-time object detection + tracking using a pre-trained YOLOv8 model
and a multi-object tracker (ByteTrack — a modern SORT-family tracker).

What this script does:
  1. Reads video input from a WEBCAM or a VIDEO FILE (OpenCV).
  2. Runs YOLOv8 (pre-trained on COCO, 80 classes) on each frame.
  3. Draws BOUNDING BOXES with class LABELS and confidence scores.
  4. Applies OBJECT TRACKING so each object keeps a consistent
     TRACKING ID across frames.
  5. Displays the result in real time (press 'q' to quit).

Usage:
    # Webcam (default)
    python detect_and_track.py

    # A specific webcam index
    python detect_and_track.py --source 1

    # A video file
    python detect_and_track.py --source my_video.mp4

    # An image (single frame)
    python detect_and_track.py --source photo.jpg

    # Save the annotated output to a file instead of showing a window
    python detect_and_track.py --source video.mp4 --save out.mp4

    # Choose a bigger model for higher accuracy (slower)
    python detect_and_track.py --model yolov8s.pt
=====================================================================
"""

import argparse
import sys

import cv2
from ultralytics import YOLO

# Distinct color for each tracking ID (used when drawing boxes).
COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 128, 0),
    (0, 128, 255), (128, 255, 0), (255, 255, 255), (0, 128, 128),
]


def get_color(track_id):
    """Return a stable color for a given tracking ID."""
    return COLORS[int(track_id) % len(COLORS)]


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 object detection & tracking")
    parser.add_argument("--source", type=str, default="0",
                        help="Video source: webcam index (0) or path to video/image")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="YOLOv8 model weights (yolov8n.pt is the light/fast one)")
    parser.add_argument("--conf", type=float, default=0.40,
                        help="Confidence threshold for detections (0-1)")
    parser.add_argument("--save", type=str, default=None,
                        help="Optional: save annotated output to a video file (e.g. out.mp4)")
    parser.add_argument("--no-track", action="store_true",
                        help="Run detection only (disable tracking)")
    return parser.parse_args()


def draw_boxes(frame, results):
    """
    Draw bounding boxes, class labels, confidence, and tracking IDs
    on the frame. `results` is a list of ultralytics Results objects
    (one per source image; we only have one source).
    """
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            # Box coordinates (top-left and bottom-right)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = result.names[cls_id]

            # Tracking ID (available only when model.track() is used)
            track_id = None
            if box.id is not None:
                track_id = int(box.id[0])

            color = get_color(track_id) if track_id is not None else (0, 255, 0)

            # Text shown above the box
            if track_id is not None:
                text = f"ID {track_id} | {label} {conf:.2f}"
            else:
                text = f"{label} {conf:.2f}"

            # Draw the rectangle and the label background
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    return frame


def main():
    args = parse_args()

    # Load the pre-trained YOLOv8 model (auto-downloads weights on first run).
    model = YOLO(args.model)

    # Resolve source: "0" means webcam, otherwise treat as a file path.
    if args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source}")
        sys.exit(1)

    # Video writer (only if --save is provided and source is a video).
    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (w, h))
        print(f"[INFO] Saving output to {args.save}")

    print("[INFO] Running... press 'q' in the window to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break  # end of video / camera disconnected

        # --- Detect (and track) objects in this frame ---
        if args.no_track:
            results = model.predict(frame, conf=args.conf, verbose=False)
        else:
            # persist=True keeps the tracker's memory across frames so IDs stay stable.
            results = model.track(frame, conf=args.conf, persist=True, verbose=False)

        # --- Draw boxes / labels / IDs ---
        frame = draw_boxes(frame, results)

        # --- Write / display ---
        if writer is not None:
            writer.write(frame)

        cv2.imshow("Object Detection & Tracking (YOLOv8) - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
