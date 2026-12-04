"""One interface over Keras, ONNX and HSEmotion models. Returns probabilities in LABELS order."""
import numpy as np
import cv2
from .common import LABELS, preprocess

# HSEmotion 8-class order: Anger Contempt Disgust Fear Happiness Neutral Sadness Surprise
HSE_INDEX = [0, 2, 3, 4, 6, 7, 5]

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def map_hsemotion(logits):
    p = softmax(logits)[:, HSE_INDEX]
    return p / p.sum(1, keepdims=True)  # contempt removed, renormalised

class Classifier:
    def __init__(self, path):
        self.path = str(path)
        self.hse = "hsemotion" in self.path
        self.kind = "baseline" if "baseline" in self.path else "efficientnet"
        if self.path.endswith(".onnx"):
            import onnxruntime as ort
            self.session = ort.InferenceSession(self.path, providers=["CPUExecutionProvider"])
            self.model = None
        else:
            from tensorflow import keras
            self.model = keras.models.load_model(self.path)

    def _prep(self, face):
        if self.hse:
            rgb = cv2.cvtColor(cv2.resize(face, (224, 224)), cv2.COLOR_BGR2RGB) / 255.0
            rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            return rgb.transpose(2, 0, 1).astype("float32")
        return preprocess(face, self.kind)

    def predict(self, faces):
        x = np.stack([self._prep(f) for f in faces]).astype("float32")
        if self.model is not None:
            return self.model.predict(x, verbose=0)
        name = self.session.get_inputs()[0].name
        out = self.session.run(None, {name: x})[0]
        return map_hsemotion(out) if self.hse else out
