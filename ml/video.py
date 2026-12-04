"""Face detection, tracking, temporal smoothing and video processing."""
import numpy as np
import cv2
from .common import LABELS, MODELS

class Detector:
    def __init__(self):
        yunet = MODELS / "yunet.onnx"
        self.yunet = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.7) if yunet.exists() else None
        if self.yunet is None:
            raise FileNotFoundError("models/yunet.onnx missing. Run: python -m ml.setup_assets")

    def __call__(self, img):
        h, w = img.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(img)
        boxes = []
        for f in (faces if faces is not None else []):
            x, y, bw, bh = f[:4].astype(int)
            x2, y2 = min(x + bw, w), min(y + bh, h)
            x, y = max(x, 0), max(y, 0)
            if x2 - x > 10 and y2 - y > 10:
                boxes.append((int(x), int(y), int(x2), int(y2)))
        return boxes

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0.0

class Tracker:
    """Greedy IoU tracker with exponential smoothing of each person's probabilities."""
    def __init__(self, alpha=0.35, min_iou=0.3, max_missed=10):
        self.alpha, self.min_iou, self.max_missed = alpha, min_iou, max_missed
        self.tracks, self.next_id = {}, 1

    def update(self, boxes, probs):
        free, out = set(self.tracks), []
        for box, p in zip(boxes, probs):
            best = max(free, key=lambda i: iou(self.tracks[i]["box"], box), default=None)
            if best is not None and iou(self.tracks[best]["box"], box) >= self.min_iou:
                free.remove(best)
                t = self.tracks[best]
                t["probs"] = self.alpha * p + (1 - self.alpha) * t["probs"]
                tid = best
            else:
                tid, self.next_id = self.next_id, self.next_id + 1
                t = self.tracks[tid] = {"probs": np.asarray(p, float)}
            t["box"], t["missed"] = box, 0
            out.append((tid, box, t["probs"]))
        for i in free:
            self.tracks[i]["missed"] += 1
            if self.tracks[i]["missed"] > self.max_missed:
                del self.tracks[i]
        return out

def decide(probs, threshold):
    i = int(np.argmax(probs))
    conf = float(probs[i])
    return ("uncertain" if conf < threshold else LABELS[i]), conf

def draw(img, box, text):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), (235, 110, 140), 2)
    cv2.putText(img, text, (x1, max(y1 - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 110, 140), 2)

def analyse_image(img, detector, clf, threshold=0.45):
    boxes = detector(img)
    faces = []
    if boxes:
        probs = clf.predict([img[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes])
        for n, (box, p) in enumerate(zip(boxes, probs), 1):
            label, conf = decide(p, threshold)
            faces.append(dict(id=n, box=box, label=label, confidence=conf,
                              scores={l: float(v) for l, v in zip(LABELS, p)}))
        for f in faces:
            draw(img, f["box"], f"#{f['id']} {f['label']} {f['confidence']:.0%}")
    return faces

def process_video(src, dst, detector, clf, threshold=0.45, max_frames=1800):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Could not read that video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(3)), int(cap.get(4)))
    # VP8/WebM plays in browsers and ships with opencv-python
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    if not out.isOpened():
        raise RuntimeError("Video encoder unavailable.")
    tracker, timeline, n = Tracker(), [], 0
    truncated = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n >= max_frames:
            truncated = True
            break
        boxes = detector(frame)
        probs = clf.predict([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]) if boxes else []
        for tid, box, p in tracker.update(boxes, probs):
            label, conf = decide(p, threshold)
            draw(frame, box, f"#{tid} {label} {conf:.0%}")
            timeline.append(dict(t=round(n / fps, 2), person=tid, label=label, confidence=conf))
        out.write(frame)
        n += 1
    cap.release(); out.release()
    if n == 0:
        raise ValueError("No frames found in that video.")
    return dict(frames=n, fps=fps, truncated=truncated, timeline=timeline)
