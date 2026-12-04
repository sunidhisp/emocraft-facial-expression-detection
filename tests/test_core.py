import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from ml.common import preprocess
from ml.data import actor_split, class_weights
from ml.infer import map_hsemotion
from ml.video import Tracker, decide, iou

client = TestClient(app)

def test_actor_splits_do_not_overlap():
    s = [actor_split(i) for i in range(1, 25)]
    assert (s.count("train"), s.count("val"), s.count("test")) == (16, 4, 4)

def test_preprocess_shapes():
    face = np.zeros((60, 50, 3), "uint8")
    assert preprocess(face, "baseline").shape == (48, 48, 1)
    assert preprocess(face, "efficientnet").shape == (224, 224, 3)

def test_rare_classes_weigh_more():
    w = class_weights(np.array([0] * 90 + [1] * 10))
    assert w[1] > w[0]

def test_hsemotion_mapping():
    logits = np.zeros((1, 8)); logits[0, 4] = 10  # Happiness
    p = map_hsemotion(logits)
    assert p.shape == (1, 7) and p.argmax() == 3 and np.isclose(p.sum(), 1)

def test_tracker_keeps_id_and_smooths():
    t = Tracker(alpha=0.35)
    a, b = np.eye(7)[3], np.eye(7)[4]
    first = t.update([(0, 0, 100, 100)], [a])[0]
    second = t.update([(5, 5, 105, 105)], [b])[0]
    assert first[0] == second[0] and second[2].argmax() == 3

def test_iou_and_low_confidence():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert decide(np.full(7, 1 / 7), 0.45)[0] == "uncertain"

def test_site_and_bad_uploads():
    assert "EmoCraft" in client.get("/").text
    assert client.get("/api/health").status_code == 200
    r = client.post("/api/image", files={"file": ("x.png", b"nope", "image/png")})
    assert r.status_code == 400
    assert client.get("/api/download/missing").status_code == 404
