"""Clip-level evaluation on RAVDESS actor-wise splits. Tune on val, report test once.
Example: python -m ml.eval_video models/hsemotion.onnx --split val
"""
import argparse
import numpy as np
import cv2
from sklearn.metrics import accuracy_score, f1_score, classification_report
from .common import LABELS, REPORTS
from .data import ravdess_items
from .infer import Classifier
from .video import Detector

def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--every", type=int, default=5)
    a = p.parse_args()
    items = ravdess_items(a.split)
    if not items:
        raise SystemExit("No RAVDESS clips found in data/ravdess")
    det, clf = Detector(), Classifier(a.model)
    truth, pred, skipped = [], [], 0
    for path, label in items:
        cap, probs, n = cv2.VideoCapture(str(path)), [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % a.every == 0 and (boxes := det(frame)):
                x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
                probs.append(clf.predict([frame[y1:y2, x1:x2]])[0])
            n += 1
        cap.release()
        if probs:
            truth.append(label); pred.append(int(np.mean(probs, axis=0).argmax()))
        else:
            skipped += 1
    ids = list(range(len(LABELS)))
    text = (f"clips={len(truth)} skipped_no_face={skipped}\n"
            f"accuracy={accuracy_score(truth, pred):.3f} "
            f"macro_f1={f1_score(truth, pred, labels=ids, average='macro', zero_division=0):.3f}\n"
            + classification_report(truth, pred, labels=ids, target_names=LABELS, zero_division=0))
    print(text)
    (REPORTS / f"ravdess_{a.split}.txt").write_text(text)

if __name__ == "__main__":
    main()
