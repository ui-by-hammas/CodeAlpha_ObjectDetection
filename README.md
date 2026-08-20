# 📹 Task 4 — Object Detection and Tracking

**CodeAlpha — Artificial Intelligence Internship**

Real-time object detection and multi-object tracking using a **pre-trained
YOLOv8** model, **OpenCV** for video handling, and **ByteTrack** (a modern
SORT-family tracker) for tracking IDs.

---

## ✨ Features

- 🎥 Real-time video input from a **webcam** or a **video file** (OpenCV).
- 🧠 **YOLOv8** (pre-trained on COCO — detects 80 object classes) for detection.
- 🟩 Draws **bounding boxes** with **class labels** and **confidence scores**.
- 🏷️ **Object tracking** — each object keeps a stable **tracking ID** across frames.
- 💾 Option to save the annotated video to a file.

---

## 🛠️ How It Works

1. **Input** — OpenCV opens the webcam or a video file frame by frame.
2. **Detection** — YOLOv8 predicts objects (class + box + confidence) on each frame.
3. **Tracking** — ByteTrack associates detections across frames so the same
   object keeps the same ID (this is the modern evolution of SORT / Deep SORT).
4. **Drawing** — bounding boxes, labels, confidence, and IDs are drawn on the frame.
5. **Display** — the annotated frame is shown in real time (press `q` to quit).

---

## 🚀 Installation & Run

```bash
# 1. (Recommended) Install CPU-only PyTorch first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Install the rest
pip install -r requirements.txt

# 3. Run (webcam by default)
python detect_and_track.py

# ... or a video file / image
python detect_and_track.py --source my_video.mp4

# ... and save the output
python detect_and_track.py --source my_video.mp4 --save out.mp4
```

> ℹ️ On first run, the script automatically downloads `yolov8n.pt` (~6 MB).
> It detects the **80 COCO classes** (person, car, dog, bicycle, etc.).

---

## ⚙️ Options

| Flag          | Description                                      | Default      |
|---------------|--------------------------------------------------|--------------|
| `--source`    | Webcam index or file path                        | `0` (webcam) |
| `--model`     | YOLOv8 weights (`yolov8n/s/m/l/x.pt`)            | `yolov8n.pt` |
| `--conf`      | Confidence threshold                             | `0.40`       |
| `--save`      | Save annotated output to a file                  | *(off)*      |
| `--no-track`  | Detection only (no tracking)                     | *(off)*      |

---

## 📁 Files

| File                | Purpose                                          |
|---------------------|--------------------------------------------------|
| `detect_and_track.py` | Main script (detection + tracking + drawing)   |
| `requirements.txt`  | Python dependencies                              |
| `sample_output/`    | Example annotated output (image/video)           |

---

## 🎥 Demo

Annotated frame with labels and tracking IDs:

![Detection Demo](sample_output/detection_demo.jpg)

---

*Project completed as part of the CodeAlpha Artificial Intelligence Internship.*
