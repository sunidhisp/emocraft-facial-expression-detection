"""Compare models on the same test split: accuracy, macro-F1, size, latency, confusion matrix.
Example: python -m ml.evaluate models/baseline.keras models/efficientnet.keras models/hsemotion.onnx
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cv2
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from .common import LABELS, REPORTS
from .data import load_fer
from .infer import Classifier

def latency_ms(clf, face, runs=50):
    clf.predict([face])  # warm-up
    t = []
    for _ in range(runs):
        s = time.perf_counter(); clf.predict([face]); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1000)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--ferplus", action="store_true")
    p.add_argument("--split", default="test", choices=["val", "test"])
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = load_fer(a.ferplus)[a.split]
    faces = [cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) for i in x]
    tag = ("ferplus_" if a.ferplus else "fer2013_") + a.split
    rows = []
    for path in a.models:
        clf, name = Classifier(path), Path(path).name.replace(".", "_")
        pred = np.concatenate([clf.predict(faces[i:i + 64]).argmax(1) for i in range(0, len(faces), 64)])
        ids = list(range(len(LABELS)))
        rows.append(dict(model=Path(path).name, accuracy=float(accuracy_score(y, pred)),
                         macro_f1=float(f1_score(y, pred, labels=ids, average="macro", zero_division=0)),
                         size_mb=Path(path).stat().st_size / 1e6, latency_ms=latency_ms(clf, faces[0])))
        (REPORTS / f"{name}_{tag}_report.txt").write_text(
            classification_report(y, pred, labels=ids, target_names=LABELS, zero_division=0))
        cm = confusion_matrix(y, pred, labels=ids, normalize="true")
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(values_format=".2f", cmap="Purples", xticks_rotation=45)
        plt.tight_layout(); plt.savefig(REPORTS / f"{name}_{tag}_confusion.png"); plt.close()
    (REPORTS / f"comparison_{tag}.json").write_text(json.dumps(rows, indent=2))
    print("| Model | Accuracy | Macro-F1 | Size (MB) | Latency (ms) |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['accuracy']:.1%} | {r['macro_f1']:.1%} | {r['size_mb']:.1f} | {r['latency_ms']:.1f} |")

if __name__ == "__main__":
    main()
