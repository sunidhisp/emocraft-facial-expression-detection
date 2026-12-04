"""Stress test: low light, blur, noise, side tilt, occluded eyes (glasses) and mouth (mask).
These are simulations; also try real photos. Example: python -m ml.robustness models/efficientnet.keras
"""
import sys, json
import numpy as np
import cv2
from sklearn.metrics import f1_score
from .common import LABELS, REPORTS
from .data import load_fer
from .infer import Classifier

def occlude(img, top, bottom):
    out = img.copy()
    out[int(img.shape[0] * top):int(img.shape[0] * bottom)] = 0
    return out

def rotate(img, deg=25):
    m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), deg, 1)
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]))

CONDITIONS = {
    "clean": lambda i: i,
    "low_light": lambda i: (i * 0.3).astype("uint8"),
    "blur": lambda i: cv2.GaussianBlur(i, (5, 5), 0),
    "noise": lambda i: np.clip(i + np.random.default_rng(0).normal(0, 20, i.shape), 0, 255).astype("uint8"),
    "tilted": rotate,
    "eyes_covered": lambda i: occlude(i, 0.25, 0.45),
    "mouth_covered": lambda i: occlude(i, 0.62, 1.0),
}

def main(path):
    x, y = load_fer()["test"]
    clf, result = Classifier(path), {}
    for name, fn in CONDITIONS.items():
        faces = [cv2.cvtColor(fn(i), cv2.COLOR_GRAY2BGR) for i in x]
        pred = np.concatenate([clf.predict(faces[i:i+64]).argmax(1) for i in range(0, len(faces), 64)])
        result[name] = dict(accuracy=float((pred == y).mean()),
                            macro_f1=float(f1_score(y, pred, labels=list(range(len(LABELS))), average="macro", zero_division=0)))
        print(f"{name:14} acc {result[name]['accuracy']:.1%}  macro-F1 {result[name]['macro_f1']:.1%}")
    (REPORTS / "robustness.json").write_text(json.dumps(result, indent=2))

if __name__ == "__main__":
    main(sys.argv[1])
